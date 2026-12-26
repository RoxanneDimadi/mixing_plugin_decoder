"""The training-data rules that decide whether settings can be learned at all."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from mixing_plugin_decoder.data.pairs import PairConfig, build_pairs, make_example
from mixing_plugin_decoder.data.pool import (
    SourceGroup,
    assert_disjoint,
    folder_groups,
    split_groups,
    synthetic_groups,
)
from mixing_plugin_decoder.data.synthetic import make_music_clip
from mixing_plugin_decoder.data.training import default_chain

CFG = PairConfig(clip_seconds=1.5, warmup_seconds=0.5)
SR = CFG.sample_rate


def test_freeze_is_never_sampled_and_reverb_controls_act() -> None:
    chain = default_chain()
    rng = np.random.default_rng(0)
    draws = [chain.sample_random_params(rng) for _ in range(50)]
    assert {d["1:reverb:freeze_mode"] for d in draws} == {0.0}
    assert "1:reverb:freeze_mode" not in chain.free_param_names()

    dry = make_music_clip(1, 1, 2.0)
    base = {**draws[0], "1:reverb:wet_level": 0.4, "1:reverb:dry_level": 0.5}
    ref = chain.render(dry, SR, base)
    for key in ("room_size", "damping", "wet_level", "width"):
        name = f"1:reverb:{key}"
        moved = {**base, name: 0.9 if base[name] < 0.5 else 0.1}
        assert np.abs(chain.render(dry, SR, moved) - ref).max() > 1e-3, key


def test_mono_cannot_separate_width_from_wet_level() -> None:
    """Why every clip is rendered in stereo."""
    chain = default_chain()
    params = chain.from_search(np.full(len(chain.free_param_names()), 0.5))
    one = {**params, "1:reverb:width": 1.0, "1:reverb:wet_level": 0.3}
    two = {**params, "1:reverb:width": 0.0, "1:reverb:wet_level": 0.6}
    stereo = make_music_clip(1, 1, 1.0)
    mono = stereo.mean(axis=0, keepdims=True)
    assert np.allclose(chain.render(mono, SR, one), chain.render(mono, SR, two), atol=1e-6)
    diff = chain.render(stereo, SR, one) - chain.render(stereo, SR, two)
    assert np.abs(diff).max() > 1e-3


def test_threshold_is_drawn_below_the_signal() -> None:
    chain = default_chain()
    dry = make_music_clip(1, 1, 1.0) * 0.2
    peak = 20 * np.log10(np.abs(dry).max())
    rng = np.random.default_rng(0)
    for _ in range(50):
        threshold = chain.sample_random_params(rng, dry)["0:compressor:threshold_db"]
        assert -40.0 <= threshold <= peak - 2.9


def test_search_scale_round_trip() -> None:
    chain = default_chain()
    z = np.random.default_rng(0).random(len(chain.free_param_names()))
    assert np.allclose(chain.to_search(chain.from_search(z)), z)


def test_whole_groups_stay_in_one_split() -> None:
    groups = synthetic_groups(20) + [SourceGroup("piano", f"p{i}") for i in range(5)]
    splits = split_groups(groups, holdout_families=("piano",))
    assert {g.family for g in splits["unseen"]} == {"piano"}
    assert sum(len(v) for v in splits.values()) == 25
    assert all(splits[name] for name in ("train", "val", "test"))
    with pytest.raises(AssertionError):
        assert_disjoint({"train": groups[:2], "test": groups[1:3]})


def test_splits_do_not_share_audio() -> None:
    """The old pipeline gave train row i and test row i the same dry clip."""
    chain = default_chain()
    splits = split_groups(synthetic_groups(12))
    clips = {
        name: [
            make_example(i, split=name, groups=splits[name], chain=chain, cfg=CFG)
            for i in range(4)
        ]
        for name in ("train", "test")
    }
    assert not {e.group for e in clips["train"]} & {e.group for e in clips["test"]}
    for a in clips["train"]:
        for b in clips["test"]:
            assert abs(np.corrcoef(a.dry[0], b.dry[0])[0, 1]) < 0.9


def test_examples_are_reproducible_and_audible() -> None:
    chain = default_chain()
    groups = synthetic_groups(4)
    one = build_pairs(3, "train", groups, chain, CFG)
    two = build_pairs(3, "train", groups, chain, CFG)
    assert np.array_equal(one.x, two.x) and np.array_equal(one.y, two.y)
    assert np.isfinite(one.x).all()
    assert one.y.shape == (3, len(chain.free_param_names()))


def test_folder_layout(tmp_path) -> None:
    for group in ("a", "b"):
        path = tmp_path / "guitar" / group / "take.wav"
        path.parent.mkdir(parents=True)
        sf.write(str(path), np.zeros(1000), SR)
    groups = folder_groups(tmp_path)
    assert [g.key for g in groups] == ["guitar/a", "guitar/b"]
