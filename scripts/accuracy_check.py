#!/usr/bin/env python3
"""Held-out accuracy gate for the default compressor+reverb plugin path.

Trains/loads the regressor, evaluates identifiable-parameter MAE and audio
embedding closeness for random / CMA-ES / warm-started CMA-ES, and fails if
the product path is not better than a weak random baseline.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, load_env  # noqa: E402
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import (  # noqa: E402
    ITOConfig,
    compare_true_vs_estimated,
    run_ito,
)
from mixing_plugin_decoder.estimators.regressor import (  # noqa: E402
    ParameterRegressor,
    pair_feature,
)
from mixing_plugin_decoder.evaluation.identifiable import filter_identifiable  # noqa: E402
from mixing_plugin_decoder.evaluation.rq2_audio import audio_closeness  # noqa: E402
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec  # noqa: E402

# Product gate: warm-started CMA-ES must beat weak random on audio match, and
# identifiable MAE must stay under a loose but non-random ceiling.
MAX_IDENT_MAE = 0.28
MAX_EMBED_L2 = 0.85
RANDOM_BUDGET = 24
PRODUCT_BUDGET = 80


def _ensure_regressor(ckpt: Path, force: bool) -> None:
    if ckpt.exists() and not force:
        return
    code = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "download_assets.py"),
            "--ensure-regressor",
            *(["--force"] if force else []),
        ],
        cwd=str(ROOT),
        check=False,
    ).returncode
    if code != 0 or not ckpt.exists():
        raise SystemExit(f"failed to create regressor at {ckpt}")


def _mae(rows: list[dict]) -> float:
    ident, _ = filter_identifiable(rows, PluginChain([PluginSpec(name="compressor"), PluginSpec(name="reverb")]))
    if not ident:
        return float("nan")
    return float(np.mean([r["abs_error"] for r in ident]))


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Shorthand for --trials 4 (CI).",
    )
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument(
        "--out",
        default="outputs/reports/accuracy_check.json",
        help="Where to write the JSON report",
    )
    args = parser.parse_args(argv)
    if args.fast:
        args.trials = min(args.trials, 4)

    ckpt = get_checkpoint_root() / "regressor.pt"
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    _ensure_regressor(ckpt, force=args.force_train)
    model = ParameterRegressor.load(ckpt)

    sr = 44100
    chain = PluginChain([PluginSpec(name="compressor"), PluginSpec(name="reverb")])
    embedder = get_embedding_backend("mel_stats")
    rng = np.random.default_rng(7)

    buckets: dict[str, list[dict[str, float]]] = {
        "random_weak": [],
        "cmaes": [],
        "cmaes_warm": [],
        "regressor": [],
    }

    for t in range(args.trials):
        dry = make_synthetic_clip(
            seconds=1.0, sample_rate=sr, kind="mix", seed=int(rng.integers(1, 50_000))
        )
        true = chain.sample_random_params(rng)
        target = chain.render(dry, sr, true)

        feat = pair_feature(embedder.embed(dry, sr), embedder.embed(target, sr))
        if feat.shape[0] != model.n_in or chain.vector_size() != model.n_out:
            raise SystemExit(
                f"regressor dims mismatch feat={feat.shape[0]}/{model.n_in} "
                f"params={chain.vector_size()}/{model.n_out}; retrain with --force-train"
            )
        x0 = model.predict(feat[None, :])[0]
        reg_params = chain.denormalize(x0)

        configs = {
            "random_weak": ITOConfig(optimizer="random", budget=RANDOM_BUDGET, seed=t),
            "cmaes": ITOConfig(optimizer="cmaes", budget=PRODUCT_BUDGET, seed=t),
            "cmaes_warm": ITOConfig(
                optimizer="cmaes", budget=PRODUCT_BUDGET, seed=t, x0=x0
            ),
        }
        for name, cfg in configs.items():
            result = run_ito(dry, target, chain, embedder, sr, cfg)
            rows = compare_true_vs_estimated(chain, true, result.best_params)
            rer = chain.render(dry, sr, result.best_params)
            close = audio_closeness(rer, target, embedder, sr)
            buckets[name].append(
                {
                    "identifiable_mae": _mae(rows),
                    "embedding_l2": float(close["embedding_l2"]),
                    "best_loss": float(result.best_loss),
                }
            )

        rows = compare_true_vs_estimated(chain, true, reg_params)
        rer = chain.render(dry, sr, reg_params)
        close = audio_closeness(rer, target, embedder, sr)
        buckets["regressor"].append(
            {
                "identifiable_mae": _mae(rows),
                "embedding_l2": float(close["embedding_l2"]),
                "best_loss": float(close["embedding_l2"]),
            }
        )

    report: dict = {"trials": args.trials, "methods": {}, "gates": {}}
    for name, rows in buckets.items():
        mae = float(np.mean([r["identifiable_mae"] for r in rows]))
        l2 = float(np.mean([r["embedding_l2"] for r in rows]))
        report["methods"][name] = {
            "identifiable_mae_mean": mae,
            "embedding_l2_mean": l2,
        }

    product = report["methods"]["cmaes_warm"]
    weak = report["methods"]["random_weak"]
    beat_random_audio = product["embedding_l2_mean"] < weak["embedding_l2_mean"]
    mae_ok = product["identifiable_mae_mean"] <= MAX_IDENT_MAE
    l2_ok = product["embedding_l2_mean"] <= MAX_EMBED_L2
    report["gates"] = {
        "max_identifiable_mae": MAX_IDENT_MAE,
        "max_embedding_l2": MAX_EMBED_L2,
        "product_beats_random_audio": beat_random_audio,
        "product_mae_ok": mae_ok,
        "product_l2_ok": l2_ok,
        "passed": bool(beat_random_audio and mae_ok and l2_ok),
    }
    report["product_path"] = "cmaes + regressor warm-start (default bridge)"
    report["caveat"] = (
        "Synthetic pedalboard clips only. Not evidence for commercial-mix accuracy. "
        "Non-identifiable params (reverb freeze/width/damping, compressor attack/release) "
        "are excluded from MAE."
    )

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["gates"]["passed"]:
        print("accuracy_check: FAILED", file=sys.stderr)
        return 1
    print(f"accuracy_check: ok -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
