#!/usr/bin/env python3
"""Run inference-time optimization on a synthetic dry/target pair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import load_yaml  # noqa: E402
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import (  # noqa: E402
    ITOConfig,
    compare_true_vs_estimated,
    run_ito,
)
from mixing_plugin_decoder.plugins.chain import chain_from_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ito.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    plugins_path = cfg.get("plugins_config", "configs/plugins_pedalboard.yaml")
    plugins = load_yaml(plugins_path)["plugins"][:2]
    chain = chain_from_config(plugins)
    sr = int(cfg.get("sample_rate", 44100))
    dry = make_synthetic_clip(seconds=0.5, sample_rate=sr, kind="mix", seed=0)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    true = chain.sample_random_params(rng)
    target = chain.render(dry, sr, true)
    embedder = get_embedding_backend(cfg.get("embedding", {}).get("name", "mel_stats"))
    result = run_ito(
        dry,
        target,
        chain,
        embedder,
        sr,
        ITOConfig(
            optimizer=cfg.get("optimizer", "cmaes"),
            budget=int(cfg.get("budget", 32)),
            metric=str(cfg.get("metric", "l2")),
            seed=int(cfg.get("seed", 0)),
        ),
    )
    rows = compare_true_vs_estimated(chain, true, result.best_params)
    out_dir = Path(cfg.get("output_dir", "outputs/ito"))
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "optimizer": result.optimizer,
        "best_loss": result.best_loss,
        "true_vs_estimated": rows,
    }
    (out_dir / "ito_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
