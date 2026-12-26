#!/usr/bin/env python3
"""Train the regressor that predicts settings from a dry/processed pair.

Sources are split into train/val/test before anything is rendered, validation picks the
stopping point, and the report sets every parameter's test error beside the error of
always answering with the training median.
"""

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
from mixing_plugin_decoder.data.pairs import build_pairs  # noqa: E402
from mixing_plugin_decoder.data.training import (  # noqa: E402
    default_chain,
    default_workers,
    load_splits,
    pair_config,
)
from mixing_plugin_decoder.embeddings.paired import FEATURE_VERSION  # noqa: E402
from mixing_plugin_decoder.estimators.regressor import (  # noqa: E402
    ParameterRegressor,
    RegressorConfig,
)
from mixing_plugin_decoder.estimators.warmstart import chain_ranges  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regressor.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Where to write the regressor weights (default: checkpoints/regressor.pt)",
    )
    parser.add_argument("--examples", type=int, default=None, help="training pairs")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument(
        "--synthetic-only", action="store_true", help="ignore real recordings"
    )
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    data, model_cfg = cfg.get("data", {}), cfg.get("model", {})
    chain = default_chain()
    splits = load_splits(cfg, synthetic_only=args.synthetic_only)
    pair_cfg = pair_config(cfg)
    counts = {
        "train": int(args.examples or data.get("n_train", 12000)),
        "val": int(data.get("n_val", 1000)),
        "test": int(data.get("n_test", 600)),
        "unseen": int(data.get("n_test", 600)),
    }
    if args.examples:
        for name in ("val", "test", "unseen"):
            counts[name] = min(counts[name], max(50, args.examples // 8))
    pairs = {}
    for name, groups in splits.items():
        if groups:
            print(f"rendering {counts[name]} {name} pairs", file=sys.stderr, flush=True)
            pairs[name] = build_pairs(
                counts[name], name, groups, chain, pair_cfg, args.workers
            )

    train, val = pairs["train"], pairs["val"]
    seed = int(cfg.get("seed", 0))
    model = ParameterRegressor(
        train.x.shape[1],
        train.y.shape[1],
        RegressorConfig(
            hidden=int(model_cfg.get("hidden", 512)),
            lr=float(model_cfg.get("lr", 1e-3)),
            epochs=int(args.epochs or model_cfg.get("epochs", 120)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            seed=seed,
        ),
    ).fit(train.x, train.y, val.x, val.y)

    names = chain.free_param_names()
    median = np.median(train.y, axis=0)
    report: dict = {}
    for name in ("test", "unseen"):
        if name not in pairs:
            continue
        y = pairs[name].y
        error = np.abs(model.predict(pairs[name].x) - y).mean(axis=0)
        guess = np.abs(median - y).mean(axis=0)
        report[name] = {
            "mae": float(error.mean()),
            "always_median_mae": float(guess.mean()),
            "families": dict(Counter(pairs[name].families)),
            "per_parameter": {
                p: {"mae": float(e), "always_median_mae": float(g)}
                for p, e, g in zip(names, error, guess, strict=True)
            },
        }

    ckpt = Path(args.checkpoint) if args.checkpoint else get_checkpoint_root() / "regressor.pt"
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    meta = {
        "features": FEATURE_VERSION,
        "param_names": names,
        "param_ranges": chain_ranges(chain),
        "plugins": [{"name": p.name, "source": p.source} for p in chain.plugins],
        "sample_rate": pair_cfg.sample_rate,
        "train_median": [float(v) for v in median],
        "train_families": dict(Counter(train.families)),
        "synthetic_only": all(f == "synthetic" for f in train.families),
        "groups": {k: sorted(g.key for g in v) for k, v in splits.items()},
        "n_train": len(train.y),
        "n_val": len(val.y),
        "epochs_run": len(model.history),
        "test_mae": report["test"]["mae"],
    }
    model.save(ckpt, meta=meta)

    payload = {
        "checkpoint": str(ckpt),
        "n_train": len(train.y),
        "n_val": len(val.y),
        "train_families": meta["train_families"],
        "epochs_run": len(model.history),
        "final_train_mae": model.history[-1]["train_mae"],
        "best_val_mae": min(h["val_mae"] for h in model.history),
        **report,
    }
    out_dir = Path(cfg.get("output_dir", "outputs/regressor"))
    if args.checkpoint:  # keep a side run's numbers beside its weights
        out_dir = ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "regressor_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
