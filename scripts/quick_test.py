#!/usr/bin/env python3
"""Quick end-to-end run with synthetic audio and pedalboard only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.data.quality import run_data_quality_checks  # noqa: E402
from mixing_plugin_decoder.data.render import render_synthetic_dataset  # noqa: E402
from mixing_plugin_decoder.data.splits import (  # noqa: E402
    assert_no_song_leakage,
    song_based_split,
)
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
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec  # noqa: E402


def main() -> int:
    sample_rate = 44100
    chain = PluginChain(
        plugins=[
            PluginSpec(name="compressor"),
            PluginSpec(name="reverb"),
        ]
    )
    frame = render_synthetic_dataset(
        chain,
        song_ids=[f"song_{i}" for i in range(5)],
        clips_per_song=2,
        seconds=0.5,
        sample_rate=sample_rate,
        seed=0,
    )
    quality = run_data_quality_checks(
        frame, param_cols=[c for c in frame.columns if c.startswith("param::")]
    )
    train, test = song_based_split(frame, test_size=0.4, seed=0)
    assert_no_song_leakage(train, test)

    dry = make_synthetic_clip(seconds=0.5, sample_rate=sample_rate, kind="mix", seed=1)
    true = chain.sample_random_params(__import__("numpy").random.default_rng(2))
    target = chain.render(dry, sample_rate, true)
    embedder = get_embedding_backend("mel_stats")
    result = run_ito(
        dry,
        target,
        chain,
        embedder,
        sample_rate,
        ITOConfig(optimizer="random", budget=16, seed=0),
    )
    rows = compare_true_vs_estimated(chain, true, result.best_params)
    identifiable, skipped = filter_identifiable(rows, chain)
    mae_table = param_mae_table(identifiable)
    abs_errors = (
        __import__("numpy").asarray([r["abs_error"] for r in identifiable], dtype=float)
        if identifiable
        else __import__("numpy").array([])
    )
    boot = bootstrap_mae(abs_errors)
    rerender = chain.render(dry, sample_rate, result.best_params)
    closeness = audio_closeness(rerender, target, embedder, sample_rate)

    summary = {
        "n_rows": int(len(frame)),
        "quality_ok": quality.ok,
        "quality_warnings": quality.warnings,
        "train_songs": sorted(train["song_id"].unique().tolist()),
        "test_songs": sorted(test["song_id"].unique().tolist()),
        "ito_loss": result.best_loss,
        "mae_table": mae_table.to_dict(orient="records"),
        "mae_bootstrap": boot,
        "non_identifiable_skipped": [r["parameter"] for r in skipped],
        "rq2": closeness,
        "true_vs_estimated": rows,
    }
    print(json.dumps(summary, indent=2))
    print("quick_test: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
