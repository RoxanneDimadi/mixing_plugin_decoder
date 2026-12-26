"""Lining up a user's dry and processed files, and searching for their settings."""

from __future__ import annotations

import numpy as np

from mixing_plugin_decoder.data.synthetic import make_music_clip
from mixing_plugin_decoder.data.training import default_chain
from mixing_plugin_decoder.embeddings.base import get_embedding_backend
from mixing_plugin_decoder.estimators.ito import ITOConfig, run_ito, search_errors
from mixing_plugin_decoder.estimators.objective import SpectralMatch
from mixing_plugin_decoder.estimators.recording_pair import prepare_pair
from mixing_plugin_decoder.evaluation.rq1_params import paired_improvement

SR = 44100
PARAMS = {
    "0:compressor:threshold_db": -24.0,
    "0:compressor:ratio": 4.0,
    "0:compressor:attack_ms": 5.0,
    "0:compressor:release_ms": 80.0,
    "1:reverb:room_size": 0.6,
    "1:reverb:damping": 0.4,
    "1:reverb:wet_level": 0.3,
    "1:reverb:dry_level": 0.5,
    "1:reverb:width": 0.8,
    "1:reverb:freeze_mode": 0.0,
}


def test_plugin_latency_is_removed() -> None:
    dry = make_music_clip(3, 1, 8.0)
    wet = default_chain().render(dry, SR, PARAMS)
    late = np.pad(wet, ((0, 0), (700, 0)))[:, : wet.shape[1]]
    pair = prepare_pair(dry, late, SR)
    assert pair.aligned and pair.lag == 700
    assert pair.dry.shape == pair.target.shape
    assert prepare_pair(dry, wet, SR).lag == 0


def test_fully_wet_reverb_is_not_mistaken_for_latency() -> None:
    dry = make_music_clip(3, 1, 5.0)
    wet = default_chain().render(dry, SR, {**PARAMS, "1:reverb:dry_level": 0.0})
    assert prepare_pair(dry, wet, SR).lag == 0


def test_unrelated_target_is_flagged() -> None:
    pair = prepare_pair(make_music_clip(3, 1, 5.0), make_music_clip(9, 4, 5.0), SR)
    assert not pair.aligned


def test_mono_target_is_flagged() -> None:
    dry = make_music_clip(3, 1, 2.0)
    assert not prepare_pair(dry, dry.mean(axis=0), SR).stereo_target


def test_search_recovers_settings_from_nearby_start() -> None:
    chain = default_chain()
    dry = make_music_clip(3, 1, 2.0)
    start = chain.from_search(np.clip(chain.to_search(PARAMS) + 0.1, 0, 1))
    target = chain.render(dry, SR, PARAMS)

    def search(budget: int):
        embedder = get_embedding_backend("mel_stats")
        config = ITOConfig(budget=budget, x0=chain.normalize(start))
        return run_ito(dry, target, chain, embedder, SR, config)

    result = search(250)
    errors = search_errors(chain, PARAMS, result.best_params)
    reverb = [e for name, e in errors.items() if ":reverb:" in name]
    assert np.mean(reverb) < 0.05
    start_loss = SpectralMatch(target).distance(chain.render(dry, SR, start))
    assert result.best_loss < 0.5 * start_loss
    assert result.best_params["1:reverb:freeze_mode"] == 0.0
    # The default seed has to repeat (cma treats 0 as "use the clock").
    assert search(20).best_params == search(20).best_params


def test_paired_improvement_needs_more_than_noise() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 0.5, 60)
    better = paired_improvement(base.tolist(), (base * 0.5).tolist())
    assert better["ci_low"] > 0
    same = paired_improvement(base.tolist(), rng.permutation(base).tolist())
    assert same["ci_low"] < 0 < same["ci_high"]
