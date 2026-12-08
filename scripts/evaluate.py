#!/usr/bin/env python3
"""Evaluate RQ1–RQ3 scaffolds and write placeholder-friendly JSON."""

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
from mixing_plugin_decoder.evaluation.identifiable import filter_identifiable  # noqa: E402
from mixing_plugin_decoder.evaluation.rq1_params import (  # noqa: E402
    bootstrap_mae,
    param_mae_table,
)
from mixing_plugin_decoder.evaluation.rq2_audio import audio_closeness  # noqa: E402
from mixing_plugin_decoder.evaluation.rq3_listening import listening_protocol  # noqa: E402
from mixing_plugin_decoder.plugins.chain import chain_from_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    plugins = cfg.get("plugins") or load_yaml("configs/plugins_pedalboard.yaml")[
        "plugins"
    ]
    chain = chain_from_config(plugins[:2])
    sr = int(cfg.get("sample_rate", 44100))
    embedder = get_embedding_backend(cfg.get("embedding", {}).get("name", "mel_stats"))
    dry = make_synthetic_clip(seconds=0.5, sample_rate=sr, kind="mix", seed=0)
    true = chain.sample_random_params(np.random.default_rng(0))
    target = chain.render(dry, sr, true)
    ito = run_ito(
        dry, target, chain, embedder, sr, ITOConfig(optimizer="random", budget=12, seed=0)
    )
    rows = compare_true_vs_estimated(chain, true, ito.best_params)
    identifiable, skipped = filter_identifiable(rows, chain)
    table = param_mae_table(identifiable)
    boot = bootstrap_mae(
        table["mae"].to_numpy() if len(table) else np.array([]),
        n_boot=int(cfg.get("evaluation", {}).get("bootstrap_samples", 200)),
    )
    rerender = chain.render(dry, sr, ito.best_params)
    rq2 = audio_closeness(rerender, target, embedder, sr)
    report = {
        "rq1": {"per_parameter": table.to_dict(orient="records"), "bootstrap": boot},
        "rq1_non_identifiable": skipped,
        "rq2": rq2,
        "rq3_protocol": listening_protocol(),
    }
    out_dir = Path(cfg.get("evaluation", {}).get("report_dir", "outputs/reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "evaluation.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
