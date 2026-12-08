#!/usr/bin/env python3
"""Train a small parameter regressor on synthetic embedding pairs and save it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, load_env, load_yaml  # noqa: E402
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


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regressor.yaml")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Where to write the regressor weights (default: checkpoints/regressor.pt)",
    )
    parser.add_argument("--songs", type=int, default=None)
    parser.add_argument("--clips-per-song", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    # Match the VST / e2e default pedalboard preset (compressor + reverb).
    plugins_cfg = load_yaml("configs/plugins_pedalboard.yaml")["plugins"]
    by_name = {str(p["name"]): p for p in plugins_cfg}
    selected = [
        by_name.get("compressor", {"name": "compressor", "source": "pedalboard"}),
        by_name.get("reverb", {"name": "reverb", "source": "pedalboard"}),
    ]
    chain = chain_from_config(selected)
    sr = int(cfg.get("sample_rate", 44100))
    n_songs = int(args.songs or cfg.get("data", {}).get("n_songs", 12))
    clips_per_song = int(
        args.clips_per_song or cfg.get("data", {}).get("clips_per_song", 4)
    )
    clip_seconds = float(cfg.get("data", {}).get("clip_seconds", 1.0))
    frame = render_synthetic_dataset(
        chain,
        song_ids=[f"song_{i}" for i in range(n_songs)],
        clips_per_song=clips_per_song,
        seconds=clip_seconds,
        sample_rate=sr,
        seed=int(cfg.get("seed", 0)),
    )
    train, test = song_based_split(
        frame, test_size=float(cfg.get("data", {}).get("test_size", 0.25)), seed=0
    )
    embed_name = cfg.get("embedding", {}).get("name", "mel_stats")
    embedder = get_embedding_backend(embed_name)

    def build_xy(split):
        xs, ys = [], []
        rng = np.random.default_rng(1)
        for _, row in split.iterrows():
            dry = make_synthetic_clip(
                seconds=clip_seconds,
                sample_rate=sr,
                kind="mix",
                seed=int(rng.integers(0, 10_000)),
            )
            params = {
                name: float(row[f"param::{name}"])
                for name in chain.param_names()
                if f"param::{name}" in row
            }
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
        hidden=int(cfg.get("model", {}).get("hidden", 128)),
        lr=float(cfg.get("model", {}).get("lr", 1e-3)),
        epochs=int(args.epochs or cfg.get("model", {}).get("epochs", 20)),
        seed=int(cfg.get("seed", 0)),
    )
    model = ParameterRegressor(x_train.shape[1], y_train.shape[1], model_cfg).fit(
        x_train, y_train
    )
    pred = model.predict(x_test)
    mae = float(np.mean(np.abs(pred - y_test)))

    out_dir = Path(cfg.get("output_dir", "outputs/regressor"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint) if args.checkpoint else get_checkpoint_root() / "regressor.pt"
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    meta = {
        "embedding": embed_name,
        "param_names": chain.param_names(),
        "plugins": [{"name": p.name, "source": p.source} for p in chain.plugins],
        "sample_rate": sr,
        "test_mae_norm": mae,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
    }
    model.meta = meta
    model.save(ckpt, meta=meta)

    payload = {
        "test_mae_norm": mae,
        "n_train": len(train),
        "n_test": len(test),
        "checkpoint": str(ckpt),
        "param_names": chain.param_names(),
    }
    (out_dir / "regressor_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
