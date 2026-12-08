"""Pedalboard chain render and normalize round-trip."""

from __future__ import annotations

import numpy as np
import pytest

from mixing_plugin_decoder.data.synthetic import make_synthetic_clip
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec
from mixing_plugin_decoder.plugins.vst3 import VST3UnavailableError, resolve_vst3_path


def test_normalize_roundtrip() -> None:
    chain = PluginChain([PluginSpec(name="gain"), PluginSpec(name="distortion")])
    rng = np.random.default_rng(0)
    params = chain.sample_random_params(rng)
    vec = chain.normalize(params)
    back = chain.denormalize(vec)
    for k in params:
        assert back[k] == pytest.approx(params[k], rel=1e-6, abs=1e-6)


def test_render_changes_audio() -> None:
    chain = PluginChain([PluginSpec(name="distortion")])
    dry = make_synthetic_clip(seconds=0.25, kind="sine", seed=0)
    params = {"0:distortion:drive_db": 25.0}
    wet = chain.render(dry, 44100, params)
    assert wet.shape[-1] == dry.shape[-1]
    assert float(np.mean(np.abs(wet - dry))) > 1e-4


def test_non_identifiable_listed() -> None:
    chain = PluginChain([PluginSpec(name="reverb"), PluginSpec(name="delay")])
    flagged = chain.non_identifiable_params()
    assert any(x.endswith(":freeze_mode") for x in flagged)


def test_vst_resolve_requires_env(monkeypatch) -> None:
    monkeypatch.delenv("WAVES_VST3_PATH", raising=False)
    with pytest.raises(VST3UnavailableError):
        resolve_vst3_path("waves")
