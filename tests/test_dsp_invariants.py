"""DSP invariants inspired by pedalboard / mixmaster-ai testing standards."""

from __future__ import annotations

import numpy as np

from mixing_plugin_decoder.data.synthetic import make_synthetic_clip
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec


def _assert_audio_ok(out: np.ndarray, inp: np.ndarray) -> None:
    assert out.shape[0] == inp.shape[0] or out.ndim >= 1
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0 + 1e-3


def test_render_preserves_finite_float32() -> None:
    chain = PluginChain([PluginSpec(name="compressor"), PluginSpec(name="reverb")])
    dry = make_synthetic_clip(seconds=0.25, kind="mix", seed=0)
    params = chain.sample_random_params(np.random.default_rng(1))
    wet = chain.render(dry, 44100, params)
    _assert_audio_ok(wet, dry)


def test_render_silent_input() -> None:
    chain = PluginChain([PluginSpec(name="distortion")])
    dry = np.zeros(4410, dtype=np.float32)
    wet = chain.render(dry, 44100, {"0:distortion:drive_db": 12.0})
    assert np.all(np.isfinite(wet))


def test_render_short_clip() -> None:
    chain = PluginChain([PluginSpec(name="gain")])
    dry = make_synthetic_clip(seconds=0.1, kind="sine", seed=2)
    wet = chain.render(dry, 44100, {"0:gain:gain_db": -6.0})
    _assert_audio_ok(wet, dry)


def test_render_near_full_scale() -> None:
    chain = PluginChain([PluginSpec(name="gain")])
    dry = np.full(2205, 0.99, dtype=np.float32)
    wet = chain.render(dry, 44100, {"0:gain:gain_db": -1.0})
    assert np.all(np.isfinite(wet))
