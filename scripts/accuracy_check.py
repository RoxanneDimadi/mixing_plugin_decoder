#!/usr/bin/env python3
"""Held-out accuracy gate for the default compressor + reverb path.

The question it answers: does listening to the audio recover the *settings*, one by
one? Parameters live on a 0-1 scale, so ignoring the audio and always giving the
training median already scores about 0.24. Each parameter must beat that, on sources
the regressor never saw, by more than sampling noise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, load_env, load_yaml  # noqa: E402
from mixing_plugin_decoder.data.pairs import make_example  # noqa: E402
from mixing_plugin_decoder.data.training import (  # noqa: E402
    default_chain,
    default_workers,
    load_splits,
    pair_config,
)
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import (  # noqa: E402
    ITOConfig,
    run_ito,
    search_errors,
)
from mixing_plugin_decoder.estimators.objective import SpectralMatch  # noqa: E402
from mixing_plugin_decoder.estimators.warmstart import (  # noqa: E402
    load_for_chain,
    predict_params,
)
from mixing_plugin_decoder.evaluation.rq1_params import paired_improvement  # noqa: E402

PRODUCT = "product"
BASELINE = "always_median"


def _ensure_regressor(ckpt: Path, args: argparse.Namespace) -> None:
    if not args.force_train and ckpt.exists():
        return
    cmd = [sys.executable, str(ROOT / "scripts" / "train_regressor.py")]
    cmd += ["--config", args.config, "--checkpoint", str(ckpt)]
    if args.train_examples:
        cmd += ["--examples", str(args.train_examples)]
    if args.synthetic_only:
        cmd += ["--synthetic-only"]
    if subprocess.run(cmd, cwd=str(ROOT), check=False).returncode or not ckpt.exists():
        raise SystemExit(f"failed to create regressor at {ckpt}")


def _trial(
    index: int, *, split: str, cfg: dict, ckpt: str, budget: int, synthetic_only: bool
) -> dict:
    import torch

    torch.set_num_threads(1)
    chain = default_chain()
    pair_cfg = pair_config(cfg)
    groups = load_splits(cfg, synthetic_only=synthetic_only)[split]
    model = load_for_chain(ckpt, chain)
    ex = make_example(index, split=split, groups=groups, chain=chain, cfg=pair_cfg)
    sr, warmup = pair_cfg.sample_rate, pair_cfg.warmup
    match = SpectralMatch(ex.wet, warmup=warmup)
    predicted = predict_params(model, chain, ex.dry, ex.wet, sr, warmup)
    median = chain.from_search(np.asarray(model.meta["train_median"]))

    def search(optimizer: str, x0=None) -> dict[str, float]:
        config = ITOConfig(
            optimizer=optimizer, budget=budget, seed=index, x0=x0, warmup=warmup
        )
        embedder = get_embedding_backend("mel_stats")
        return run_ito(ex.dry, ex.wet, chain, embedder, sr, config).best_params

    estimates = {
        BASELINE: median,
        "random_search": search("random"),
        "cmaes_cold": search("cmaes"),
        "regressor": predicted,
        PRODUCT: search("cmaes", chain.normalize(predicted)),
    }
    return {
        "group": ex.group,
        "unprocessed_distance": match.distance(ex.dry),
        "methods": {
            name: {
                "errors": search_errors(chain, ex.params, params),
                "distance": match.distance(chain.render(ex.dry, sr, params)),
            }
            for name, params in estimates.items()
        },
    }


def summarize(trials: list[dict], overall_only: bool = False) -> dict:
    methods = {}
    for name in trials[0]["methods"]:
        rows = [t["methods"][name] for t in trials]
        per_param = {
            p: float(np.mean([r["errors"][p] for r in rows])) for p in rows[0]["errors"]
        }
        methods[name] = {
            "mae": float(np.mean(list(per_param.values()))),
            "spectral_distance_db": float(np.mean([r["distance"] for r in rows])),
            "per_parameter_mae": per_param,
        }
    improvement = {
        p: paired_improvement(
            [t["methods"][BASELINE]["errors"][p] for t in trials],
            [t["methods"][PRODUCT]["errors"][p] for t in trials],
            groups=[t["group"] for t in trials],
        )
        for p in trials[0]["methods"][PRODUCT]["errors"]
    }
    overall = paired_improvement(
        [np.mean(list(t["methods"][BASELINE]["errors"].values())) for t in trials],
        [np.mean(list(t["methods"][PRODUCT]["errors"].values())) for t in trials],
        groups=[t["group"] for t in trials],
    )
    not_recovered = [p for p, d in improvement.items() if d["ci_low"] <= 0]
    closer = (
        methods[PRODUCT]["spectral_distance_db"]
        < methods["random_search"]["spectral_distance_db"]
    )
    return {
        "trials": len(trials),
        "source_groups": len({t["group"] for t in trials}),
        "unprocessed_distance_db": float(
            np.mean([t["unprocessed_distance"] for t in trials])
        ),
        "methods": methods,
        "improvement_over_always_median": improvement,
        "overall_improvement": overall,
        "parameters_not_recovered": not_recovered,
        "audio_closer_than_random_search": closer,
        "passed": bool(
            closer
            and overall["ci_low"] > 0
            and (overall_only or not not_recovered)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regressor.yaml")
    parser.add_argument("--trials", type=int, default=60, help="per split")
    parser.add_argument("--budget", type=int, default=300, help="renders per search")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--train-examples", type=int, default=None)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test", "unseen"],
        choices=["val", "test", "unseen"],
        help="use val while tuning; test and unseen are for final numbers",
    )
    parser.add_argument(
        "--overall-only",
        action="store_true",
        help="gate on the mean over parameters, for runs too short to judge each one",
    )
    parser.add_argument("--out", default="outputs/reports/accuracy_check.json")
    args = parser.parse_args(argv)

    ckpt = Path(args.checkpoint or get_checkpoint_root() / "regressor.pt")
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    _ensure_regressor(ckpt, args)
    cfg = load_yaml(args.config)
    splits = load_splits(cfg, synthetic_only=args.synthetic_only)

    # Refuse to score a model on anything it was trained or tuned on.
    seen = load_for_chain(ckpt, default_chain()).meta["groups"]
    used = set(seen["train"]) | (set() if args.splits == ["val"] else set(seen["val"]))
    report: dict = {"budget": args.budget, "checkpoint": str(ckpt), "splits": {}}
    for split in args.splits:
        if not splits[split]:
            continue
        leaked = used & {g.key for g in splits[split]}
        if leaked:
            raise SystemExit(
                f"{len(leaked)} {split} sources were used in training, "
                f"e.g. {min(leaked)}. Retrain with --force-train."
            )
        task = partial(
            _trial,
            split=split,
            cfg=cfg,
            ckpt=str(ckpt),
            budget=args.budget,
            synthetic_only=args.synthetic_only,
        )
        with ProcessPoolExecutor(args.workers) as pool:
            trials = list(pool.map(task, range(args.trials)))
        report["splits"][split] = summarize(trials, args.overall_only)
        report["splits"][split]["raw"] = trials

    report["passed"] = all(s["passed"] for s in report["splits"].values())
    report["caveat"] = (
        "Targets are rendered with the same plugins the search uses. This is not "
        "evidence about finished commercial mixes or about other plugins."
    )
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for split, s in report["splits"].items():
        print(f"\n{split}: {s['trials']} trials from {s['source_groups']} sources")
        print(f"{'parameter':32s}" + "".join(f"{m:>15s}" for m in s["methods"]))
        for p in s["improvement_over_always_median"]:
            cells = [m["per_parameter_mae"][p] for m in s["methods"].values()]
            flag = "  NOT RECOVERED" if p in s["parameters_not_recovered"] else ""
            print(f"{p:32s}" + "".join(f"{c:15.3f}" for c in cells) + flag)
        for label, key in (
            ("mean setting error", "mae"),
            ("audio distance (dB)", "spectral_distance_db"),
        ):
            cells = [m[key] for m in s["methods"].values()]
            print(f"{label:32s}" + "".join(f"{c:15.3f}" for c in cells))
    print(f"\naccuracy_check: {'ok' if report['passed'] else 'FAILED'} -> {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
