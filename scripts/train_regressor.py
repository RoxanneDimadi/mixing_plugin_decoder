#!/usr/bin/env python3
"""Train a small parameter regressor on synthetic embedding pairs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import load_yaml  # noqa: E402
from mixing_plugin_decoder.data.render import render_synthetic_dataset  # noqa: E402
from mixing_plugin_decoder.data.splits import song_based_split  # noqa: E402
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.regressor import (  # noqa: E402
    ParameterRegressor,
    RegressorConfig,
    pair_feature,
)
from mixing_plugin_decoder.plugins.chain import chain_from_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/regressor.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    plugins = load_yaml("configs/plugins_pedalboard.yaml")["plugins"][:2]
    chain = chain_from_config(plugins)
    sr = int(cfg.get("sample_rate", 44100))
    frame = render_synthetic_dataset(
        chain,
        song_ids=[f"song_{i}" for i in range(8)],
        clips_per_song=3,
        seconds=0.4,
        sample_rate=sr,
        seed=int(cfg.get("seed", 0)),
    )
    train, test = song_based_split(
        frame, test_size=float(cfg.get("data", {}).get("test_size", 0.25)), seed=0
    )
    embedder = get_embedding_backend(cfg.get("embedding", {}).get("name", "mel_stats"))

    def build_xy(split):
        xs, ys = [], []
        rng = np.random.default_rng(1)
        for _, row in split.iterrows():
            dry = make_synthetic_clip(seconds=0.4, sample_rate=sr, kind="mix", seed=int(rng.integers(0, 10_000)))
            params = {
                name: float(row[f"param::{name}"])
                for name in chain.param_names()
                if f"param::{name}" in row
            }
            # row stores normalized params; denormalize for render
            native = chain.denormalize(
                np.asarray([params[n] for n in chain.param_names()], dtype=np.float64)
            )
            wet = chain.render(dry, sr, native)
            feat = pair_feature(embedder.embed(dry, sr), embedder.embed(wet, sr))
            xs.append(feat)
            ys.append([params[n] for n in chain.param_names()])
        return np.stack(xs), np.stack(ys)

    x_train, y_train = build_xy(train)
    x_test, y_test = build_xy(test)
    model_cfg = RegressorConfig(
        hidden=int(cfg.get("model", {}).get("hidden", 64)),
        lr=float(cfg.get("model", {}).get("lr", 1e-3)),
        epochs=int(cfg.get("model", {}).get("epochs", 5)),
        seed=int(cfg.get("seed", 0)),
    )
    model = ParameterRegressor(x_train.shape[1], y_train.shape[1], model_cfg).fit(
        x_train, y_train
    )
    pred = model.predict(x_test)
    mae = float(np.mean(np.abs(pred - y_test)))
    out_dir = Path(cfg.get("output_dir", "outputs/regressor"))
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"test_mae_norm": mae, "n_train": len(train), "n_test": len(test)}
    (out_dir / "regressor_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
