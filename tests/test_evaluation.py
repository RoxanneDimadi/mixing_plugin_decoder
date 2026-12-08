"""RQ1–RQ3 evaluation helpers."""

from __future__ import annotations

import numpy as np

from mixing_plugin_decoder.data.synthetic import make_synthetic_clip
from mixing_plugin_decoder.embeddings.base import get_embedding_backend
from mixing_plugin_decoder.evaluation.identifiable import filter_identifiable
from mixing_plugin_decoder.evaluation.rq1_params import bootstrap_mae, param_mae_table
from mixing_plugin_decoder.evaluation.rq2_audio import audio_closeness
from mixing_plugin_decoder.evaluation.rq3_listening import listening_protocol
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec


def test_filter_identifiable() -> None:
    chain = PluginChain([PluginSpec(name="reverb")])
    rows = [
        {"parameter": "0:reverb:room_size", "abs_error": 0.1, "non_identifiable": False},
        {
            "parameter": "0:reverb:freeze_mode",
            "abs_error": 0.9,
            "non_identifiable": True,
        },
    ]
    good, skipped = filter_identifiable(rows, chain)
    assert len(good) == 1
    assert len(skipped) == 1


def test_bootstrap_and_table() -> None:
    rows = [
        {"parameter": "p1", "abs_error": 0.2, "non_identifiable": False},
        {"parameter": "p1", "abs_error": 0.4, "non_identifiable": False},
        {"parameter": "p2", "abs_error": 0.1, "non_identifiable": False},
    ]
    table = param_mae_table(rows)
    assert set(table["parameter"]) == {"p1", "p2"}
    boot = bootstrap_mae(np.array([0.2, 0.4, 0.1]), n_boot=50, seed=0)
    assert boot["ci_low"] <= boot["mae"] <= boot["ci_high"]


def test_audio_closeness_and_listening() -> None:
    a = make_synthetic_clip(seconds=0.2, kind="sine", seed=0)
    b = make_synthetic_clip(seconds=0.2, kind="noise", seed=1)
    metrics = audio_closeness(a, b, get_embedding_backend("mel_stats"), 44100)
    assert "mr_stft_loss" in metrics and "embedding_l2" in metrics
    proto = listening_protocol()
    assert "conditions" in proto
