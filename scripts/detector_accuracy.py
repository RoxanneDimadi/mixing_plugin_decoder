#!/usr/bin/env python3
"""Held-out test of effect detection: which effects are on, and how close the knobs are.

Every clip carries a random mix of effects, from none to about eight. A setting of an effect the
detector missed is scored as if it had answered the training median, so missing hard
cases cannot make the setting errors look better.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, load_env, load_yaml  # noqa: E402
from mixing_plugin_decoder.data.strip import make_strip_example, strip_from_config  # noqa: E402
from mixing_plugin_decoder.data.training import (  # noqa: E402
    default_workers,
    load_splits,
    pair_config,
)
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.embeddings.strip_features import strip_features  # noqa: E402
from mixing_plugin_decoder.estimators.propose import propose_effects  # noqa: E402
from mixing_plugin_decoder.estimators.strip import (  # noqa: E402
    StripSearch,
    estimate_strip,
    pick_effects,
)
from mixing_plugin_decoder.estimators.strip_model import StripModel  # noqa: E402
from mixing_plugin_decoder.evaluation.rq1_params import paired_improvement  # noqa: E402

METHODS = ("old_proposer", "detector_only", "product")


def _trial(
    task: tuple[str, int], *, split: str, cfg: dict, ckpt: str, budget: int, old: bool
) -> dict:
    import torch

    torch.set_num_threads(1)
    family, index = task
    strip, pair_cfg = strip_from_config(cfg), pair_config(cfg)
    chain, owner = strip.chain, strip.param_owner()
    groups = [g for g in load_splits(cfg)[split] if g.family == family]
    model = StripModel.load(ckpt, strip)
    ex = make_strip_example(index, split=split, groups=groups, strip=strip, cfg=pair_cfg)
    sr, warmup = pair_cfg.sample_rate, pair_cfg.warmup
    truth = chain.to_search(ex.params)
    median = np.asarray(model.meta["train_median"])

    feats = strip_features(ex.dry, ex.wet, sr, warmup=warmup)
    prob, direct = (v[0] for v in model.predict(feats[None]))
    found = estimate_strip(
        ex.dry, ex.wet, strip, model, sr, warmup, StripSearch(budget=budget, seed=index)
    )
    answers = {
        "detector_only": (pick_effects(strip, prob), direct),
        "product": (set(found.active), chain.to_search(found.params)),
    }
    if old:
        # The previous detector ranks single effects and cannot say how many there are,
        # so it is given the true number. It has no shelves and no saturation.
        ranked = propose_effects(
            ex.dry,
            ex.wet,
            get_embedding_backend("mel_stats"),
            sr,
            top_k=max(1, len(ex.active)),
            budget_per_effect=16,
        )
        named = {strip.names.index(p.effect) for p in ranked} if ex.active else set()
        answers["old_proposer"] = (named, median)

    methods = {}
    for name, (active, settings) in answers.items():
        known = np.isin(owner, sorted(active))
        guess = np.where(known, settings, median)
        methods[name] = {
            "active": sorted(int(i) for i in active),
            "errors": np.abs(guess - truth).tolist(),
        }
    return {
        "family": family,
        "group": ex.group,
        "active": sorted(int(i) for i in ex.active),
        "median_errors": np.abs(median - truth).tolist(),
        "methods": methods,
        "untouched_distance": found.untouched_loss,
        "distance": found.loss,
    }


def summarize(trials: list[dict], cfg: dict) -> dict:
    strip = strip_from_config(cfg)
    names, owner = strip.names, strip.param_owner()
    truth = np.array([[i in t["active"] for i in range(len(names))] for t in trials])
    groups = [t["group"] for t in trials]
    out: dict = {
        "trials": len(trials),
        "source_groups": len(set(groups)),
        "mean_effects_per_clip": float(truth.sum(axis=1).mean()),
        "untouched_distance_db": float(np.mean([t["untouched_distance"] for t in trials])),
        "distance_db": float(np.mean([t["distance"] for t in trials])),
        "methods": {},
        "settings": {},
    }
    for method in METHODS:
        if method not in trials[0]["methods"]:
            continue
        said = np.array(
            [
                [i in t["methods"][method]["active"] for i in range(len(names))]
                for t in trials
            ]
        )
        right = said & truth
        out["methods"][method] = {
            "exactly_right": float((said == truth).all(axis=1).mean()),
            "found": float(right.sum() / max(1, truth.sum())),
            "correct_when_named": float(right.sum() / max(1, said.sum())),
            "effects": {
                name: {
                    "clips": int(truth[:, i].sum()),
                    "found": float(right[:, i].sum() / max(1, truth[:, i].sum())),
                    "false_alarms": int((said & ~truth)[:, i].sum()),
                }
                for i, name in enumerate(names)
            },
        }
    for j, param in enumerate(strip.chain.free_param_names()):
        rows = [t for t in trials if owner[j] in t["active"]]
        if len(rows) < 5:
            continue
        base = [t["median_errors"][j] for t in rows]
        ours = [t["methods"]["product"]["errors"][j] for t in rows]
        gain = paired_improvement(base, ours, groups=[t["group"] for t in rows])
        out["settings"][param] = {
            "clips": len(rows),
            "always_median": float(np.mean(base)),
            "error": float(np.mean(ours)),
            "beats_median": bool(gain["ci_low"] > 0),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/strip.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["val", "test", "unseen"])
    parser.add_argument("--families", nargs="+", default=["guitar", "vocals"])
    parser.add_argument("--trials", type=int, default=100, help="per family")
    parser.add_argument("--budget", type=int, default=800, help="renders per clip")
    parser.add_argument("--no-old", action="store_true", help="skip the old proposer")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--out", default="outputs/reports/detector_accuracy.json")
    args = parser.parse_args(argv)

    ckpt = Path(args.checkpoint or get_checkpoint_root() / "detector.pt")
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    cfg = load_yaml(args.config)
    strip = strip_from_config(cfg)
    seen = StripModel.load(ckpt, strip).meta["groups"]
    used = set(seen["train"]) | (set() if args.split == "val" else set(seen["val"]))
    groups = load_splits(cfg)[args.split]
    if leaked := used & {g.key for g in groups}:
        raise SystemExit(f"{len(leaked)} {args.split} sources were used in training")
    if missing := set(args.families) - {g.family for g in groups}:
        raise SystemExit(f"no {args.split} recordings for {sorted(missing)}")

    tasks = [(f, i) for f in args.families for i in range(args.trials)]
    run = partial(
        _trial,
        split=args.split,
        cfg=cfg,
        ckpt=str(ckpt),
        budget=args.budget,
        old=not args.no_old,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        trials = list(pool.map(run, tasks))
    report = {"split": args.split, "budget": args.budget, "families": {}}
    for family in args.families:
        mine = [t for t in trials if t["family"] == family]
        report["families"][family] = {**summarize(mine, cfg), "raw": mine}
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for family, s in report["families"].items():
        print(
            f"\n{family}: {s['trials']} clips from {s['source_groups']} sources, "
            f"{s['mean_effects_per_clip']:.1f} effects each; audio distance "
            f"{s['untouched_distance_db']:.2f} -> {s['distance_db']:.2f} dB"
        )
        for method, m in s["methods"].items():
            print(
                f"  {method:14s} exactly right {m['exactly_right']:.0%}, "
                f"found {m['found']:.0%}, right when named {m['correct_when_named']:.0%}"
            )
        for name, e in s["methods"]["product"]["effects"].items():
            print(
                f"  {name:12s} found {e['found']:4.0%} of {e['clips']:3d}, "
                f"false alarms {e['false_alarms']}"
            )
        for name, e in s["settings"].items():
            flag = "" if e["beats_median"] else "  NOT RECOVERED"
            print(f"  {name:34s} {e['always_median']:.3f} -> {e['error']:.3f}{flag}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
