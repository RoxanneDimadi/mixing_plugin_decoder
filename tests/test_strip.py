"""Effect detector: the strip's effects, its measurements, and the on/off search."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mixing_plugin_decoder.config import load_yaml
from mixing_plugin_decoder.data.pairs import PairConfig
from mixing_plugin_decoder.data.pool import split_groups, synthetic_groups
from mixing_plugin_decoder.data.strip import (
    build_strip_pairs,
    make_strip_example,
    strip_from_config,
)
from mixing_plugin_decoder.data.synthetic import make_music_clip
from mixing_plugin_decoder.embeddings.strip_features import (
    STRIP_FEATURE_VERSION,
    echo_peaks,
    strip_features,
)
from mixing_plugin_decoder.estimators.strip import (
    StripSearch,
    estimate_strip,
    pick_effects,
)
from mixing_plugin_decoder.estimators.strip_model import StripModel
from mixing_plugin_decoder.estimators.warmstart import chain_ranges
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec
from mixing_plugin_decoder.plugins.labels import format_value, param_label

ROOT = Path(__file__).resolve().parents[1]
SR = 44100
CFG = PairConfig(clip_seconds=1.5, warmup_seconds=0.5)
STRIP = strip_from_config(load_yaml("configs/strip.yaml"))


def _index(name: str) -> int:
    return STRIP.names.index(name)


@pytest.fixture(scope="module")
def model() -> StripModel:
    groups = split_groups(synthetic_groups(12))
    train = build_strip_pairs(40, "train", groups["train"], STRIP, CFG)
    val = build_strip_pairs(10, "val", groups["val"], STRIP, CFG)
    fitted = StripModel(
        train.x.shape[1], train.on.shape[1], STRIP.param_owner(), hidden=32
    ).fit(train, val, epochs=2)
    fitted.meta = {
        "features": STRIP_FEATURE_VERSION,
        "param_ranges": chain_ranges(STRIP.chain),
    }
    return fitted


def test_saturation_adds_even_harmonics_and_distortion_does_not() -> None:
    t = np.arange(SR) / SR
    tone = np.tile(0.3 * np.sin(2 * np.pi * 440 * t), (2, 1)).astype(np.float32)

    def second_harmonic(name: str) -> float:
        chain = PluginChain([PluginSpec(name)])
        out = chain.render(tone, SR, {f"0:{name}:drive_db": 18.0})[0]
        spectrum = np.abs(np.fft.rfft(out * np.hanning(out.size)))
        return float(spectrum[880] / spectrum[440])

    assert second_harmonic("saturation") > 0.03
    assert second_harmonic("distortion") < 1e-3


def test_saturation_leaves_quiet_audio_alone() -> None:
    quiet = make_music_clip(1, 1, 1.0)
    quiet *= 1e-3 / np.abs(quiet).max()
    chain = PluginChain([PluginSpec("saturation")])
    out = chain.render(quiet, SR, {"0:saturation:drive_db": 12.0})
    assert np.std(out) == pytest.approx(np.std(quiet), rel=0.03)


def test_custom_effects_keep_their_place_in_the_chain() -> None:
    dry = make_music_clip(1, 1, 1.0)
    params = {"gain:gain_db": 12.0, "saturation:drive_db": 20.0}

    def render(order: list[str]) -> np.ndarray:
        chain = PluginChain([PluginSpec(n) for n in order])
        named = {f"{order.index(k.split(':')[0])}:{k}": v for k, v in params.items()}
        return chain.render(dry, SR, named)

    first, last = render(["gain", "saturation"]), render(["saturation", "gain"])
    assert np.abs(first - last).max() > 1e-2


def test_rivals_are_never_on_together() -> None:
    rng = np.random.default_rng(0)
    draws = [STRIP.draw_active(rng) for _ in range(400)]
    assert set() in draws
    for active in draws:
        assert not any(STRIP.rivals(i) & active for i in active)
    assert set.union(*draws) == set(range(len(STRIP.names)))

    sure = np.zeros(len(STRIP.names))
    sure[_index("saturation")], sure[_index("distortion")] = 0.7, 0.9
    assert pick_effects(STRIP, sure) == {_index("distortion")}


def test_effects_nobody_can_hear_are_labelled_off() -> None:
    groups = synthetic_groups(4)
    for i in range(12):
        ex = make_strip_example(i, split="train", groups=groups, strip=STRIP, cfg=CFG)
        again = STRIP.chain.render(ex.dry, SR, ex.params, bypass=STRIP.off(ex.active))
        assert np.array_equal(ex.wet, again)
        if not ex.active:
            assert np.array_equal(ex.wet, ex.dry)


def test_echo_time_is_read_from_the_audio() -> None:
    dry = make_music_clip(3, 1, 3.0)
    chain = PluginChain([PluginSpec("delay")])
    wet = chain.render(
        dry,
        SR,
        {"0:delay:delay_seconds": 0.317, "0:delay:feedback": 0.3, "0:delay:mix": 0.3},
    )
    times, heights, _ = echo_peaks(dry.mean(axis=0), wet.mean(axis=0), SR)
    assert times[0] == pytest.approx(0.317, abs=1e-3)
    assert heights[0] > 10


def test_features_are_finite_and_fixed_length() -> None:
    dry = make_music_clip(1, 1, 2.0)
    size = strip_features(dry, dry, SR).size
    for a, b in ((dry, np.zeros_like(dry)), (np.zeros_like(dry), dry), (dry[:, :1500],) * 2):
        feats = strip_features(a, b, SR)
        assert feats.size == size and np.isfinite(feats).all()


def test_search_never_ends_worse_than_the_detector(model: StripModel) -> None:
    groups = synthetic_groups(4)
    for i in range(3):
        ex = make_strip_example(i, split="val", groups=groups, strip=STRIP, cfg=CFG)
        args = (ex.dry, ex.wet, STRIP, model, SR, CFG.warmup)
        quick = estimate_strip(*args, StripSearch(budget=0))
        full = estimate_strip(*args, StripSearch(budget=120))
        # Dropping an effect may cost a little, up to the margin it had to earn.
        assert full.loss <= quick.loss + max(0.02, 0.06 * quick.loss) * len(STRIP.names)
        chain, params = full.as_chain(STRIP)
        assert [p.name for p in chain.plugins] == [STRIP.names[i] for i in full.active]
        assert set(params) == set(chain.param_names())


def test_checkpoint_round_trip_and_mismatch(model: StripModel, tmp_path: Path) -> None:
    path = model.save(tmp_path / "detector.pt", model.meta)
    x = np.random.default_rng(0).normal(size=(2, model.sizes["n_in"])).astype(np.float32)
    again = StripModel.load(path, STRIP)
    assert all(np.allclose(a, b) for a, b in zip(model.predict(x), again.predict(x), strict=True))
    model.save(tmp_path / "old.pt", {**model.meta, "param_ranges": {}})
    with pytest.raises(ValueError, match="Retrain"):
        StripModel.load(tmp_path / "old.pt", STRIP)


def test_bridge_detects_effects_when_no_chain_is_named(
    model: StripModel, tmp_path: Path
) -> None:
    ckpt = model.save(tmp_path / "detector.pt", model.meta)
    dry = make_music_clip(1, 1, 2.0)
    chain = PluginChain([PluginSpec("distortion")])
    wet = chain.render(dry, SR, {"0:distortion:drive_db": 25.0})
    for name, audio in (("dry", dry), ("wet", wet)):
        sf.write(str(tmp_path / f"{name}.wav"), audio.T, SR)
    request = {
        "budget": 60,
        "session": {
            "dry_wav": str(tmp_path / "dry.wav"),
            "target_wav": str(tmp_path / "wet.wav"),
            "chain": [],
        },
    }
    (tmp_path / "request.json").write_text(json.dumps(request), encoding="utf-8")
    command = [sys.executable, str(ROOT / "scripts" / "estimate_from_request.py")]
    command += ["--request-json", str(tmp_path / "request.json")]
    command += ["--output-json", str(tmp_path / "result.json")]
    command += ["--detector-checkpoint", str(ckpt)]
    subprocess.run(command, cwd=str(ROOT), check=True)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["ok"] and "summary" in result, result["notes"]
    assert len(result["effect_proposals"]) == len(STRIP.names)
    for row in result["rows"]:
        assert row["label"] and row["display"] and row["has_reference"] is False


def test_labels_read_like_a_plugin() -> None:
    assert param_label("peak_eq", "cutoff_frequency_hz") == "EQ bell: frequency"
    assert param_label("saturation", "drive_db") == "Saturation: drive"
    assert format_value("cutoff_frequency_hz", 2500) == "2.50 kHz"
    assert format_value("gain_db", 3) == "+3.0 dB"
    assert format_value("delay_seconds", 0.25) == "250 ms"
    assert format_value("ratio", 4) == "4.0:1"
