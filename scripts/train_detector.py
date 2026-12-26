#!/usr/bin/env python3
"""Train the detector that names the effects in a processed track and reads their knobs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, load_env, load_yaml  # noqa: E402
from mixing_plugin_decoder.data.strip import build_strip_pairs, strip_from_config  # noqa: E402
from mixing_plugin_decoder.data.training import (  # noqa: E402
    default_workers,
    load_splits,
    pair_config,
)
from mixing_plugin_decoder.embeddings.strip_features import STRIP_FEATURE_VERSION  # noqa: E402
from mixing_plugin_decoder.estimators.strip_model import StripModel  # noqa: E402
from mixing_plugin_decoder.estimators.warmstart import chain_ranges  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/strip.yaml")
    parser.add_argument("--checkpoint", default=None, help="default: checkpoints/detector.pt")
    parser.add_argument("--examples", type=int, default=None, help="training pairs")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    data, model_cfg = cfg["data"], cfg["model"]
    strip = strip_from_config(cfg)
    pair_cfg = pair_config(cfg)
    splits = load_splits(cfg, synthetic_only=args.synthetic_only)
    counts = {
        "train": int(args.examples or data["n_train"]),
        "val": int(data["n_val"]),
        "test": int(data["n_test"]),
    }
    if args.examples:
        for name in ("val", "test"):
            counts[name] = min(counts[name], max(30, args.examples // 10))
    sets = {}
    for name, count in counts.items():
        print(f"rendering {count} {name} pairs", file=sys.stderr, flush=True)
        sets[name] = build_strip_pairs(
            count, name, splits[name], strip, pair_cfg, args.workers
        )
    train, val, test = sets["train"], sets["val"], sets["test"]

    model = StripModel(
        train.x.shape[1],
        train.on.shape[1],
        strip.param_owner(),
        hidden=int(model_cfg["hidden"]),
        dropout=float(model_cfg["dropout"]),
        seed=int(cfg.get("seed", 0)),
    ).fit(
        train,
        val,
        lr=float(model_cfg["lr"]),
        epochs=int(args.epochs or model_cfg["epochs"]),
    )

    owner = strip.param_owner()
    used = train.on[:, owner] > 0
    median = np.array(
        [
            np.median(train.y[used[:, j], j]) if used[:, j].any() else 0.5
            for j in range(owner.size)
        ]
    )
    prob, setting = model.predict(test.x)
    hit, on = prob > 0.5, test.on > 0
    report = {
        "checkpoint": "",
        "n_train": len(train.x),
        "train_families": dict(Counter(train.families)),
        "epochs_run": len(model.history),
        "history_last": model.history[-1],
        "test_exact_set": float(np.mean((hit == on).all(axis=1))),
        "test_effects": {
            name: {
                "found": float(np.mean(hit[on[:, i], i])) if on[:, i].any() else None,
                "false_alarm": float(np.mean(hit[~on[:, i], i])),
            }
            for i, name in enumerate(strip.names)
        },
        "test_settings": {
            name: {
                "error": float(np.abs(setting - test.y)[on[:, owner[j]], j].mean()),
                "always_median": float(np.abs(median[j] - test.y)[on[:, owner[j]], j].mean()),
            }
            for j, name in enumerate(strip.chain.free_param_names())
            if on[:, owner[j]].any()
        },
    }
    ckpt = Path(args.checkpoint or get_checkpoint_root() / "detector.pt")
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    model.save(
        ckpt,
        {
            "features": STRIP_FEATURE_VERSION,
            "param_ranges": chain_ranges(strip.chain),
            "train_median": median.tolist(),
            "groups": {k: sorted(g.key for g in v) for k, v in splits.items()},
            "n_train": len(train.x),
            "epochs_run": len(model.history),
            "test_exact_set": report["test_exact_set"],
        },
    )
    report["checkpoint"] = str(ckpt)
    out_dir = ckpt.parent if args.checkpoint else ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    (out_dir / "detector_metrics.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
