"""Local MUSDB / Aalto discovery and AFx-Rep loader (skips if data/ckpt absent)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mixing_plugin_decoder.config import get_checkpoint_root, get_data_root, load_env
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip
from mixing_plugin_decoder.embeddings.afx_rep import AFxRepEmbedding
from mixing_plugin_decoder.embeddings.base import get_embedding_backend

load_env()

DATA_ROOT = get_data_root()
CKPT = get_checkpoint_root() / "afx_rep.pt"


def _has_musdb() -> bool:
    try:
        from mixing_plugin_decoder.data.musdb import discover_musdb

        return len(discover_musdb(DATA_ROOT, splits=("train",))) > 0
    except Exception:
        return False


def _has_aalto() -> bool:
    try:
        from mixing_plugin_decoder.data.aalto import discover_aalto_pairs

        return len(discover_aalto_pairs(DATA_ROOT, limit=1)) > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_musdb(), reason="MUSDB18-HQ not at MPD_DATA_ROOT")
def test_discover_musdb_finds_train_songs() -> None:
    from mixing_plugin_decoder.data.musdb import discover_musdb

    tracks = discover_musdb(DATA_ROOT, splits=("train",))
    assert len(tracks) >= 10
    audio, sr = tracks[0].load("mixture", start_sec=0.0, duration_sec=0.5, mono=True)
    assert sr > 0
    assert audio.shape[-1] > 100


@pytest.mark.skipif(not _has_aalto(), reason="Aalto processed pairs not at MPD_DATA_ROOT")
def test_discover_aalto_pairs() -> None:
    from mixing_plugin_decoder.data.aalto import discover_aalto_pairs

    pairs = discover_aalto_pairs(DATA_ROOT, limit=3)
    assert len(pairs) == 3
    dry, sr = pairs[0].load_dry(mono=True)
    wet, sr2 = pairs[0].load_wet(mono=True)
    assert sr == sr2
    assert dry.shape[-1] > 0 and wet.shape[-1] > 0


@pytest.mark.skipif(not _has_musdb(), reason="MUSDB18-HQ not at MPD_DATA_ROOT")
def test_render_musdb_smoke() -> None:
    from mixing_plugin_decoder.data.render import render_musdb_dataset
    from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec

    chain = PluginChain([PluginSpec(name="compressor"), PluginSpec(name="reverb")])
    frame = render_musdb_dataset(
        chain,
        DATA_ROOT,
        clips_per_song=1,
        seconds=0.5,
        sample_rate=44100,
        seed=0,
        splits=("train",),
        limit_songs=2,
    )
    assert len(frame) == 2
    assert frame["source"].iloc[0] == "musdb"
    assert any(c.startswith("param::") for c in frame.columns)


@pytest.mark.skipif(not CKPT.exists(), reason="checkpoints/afx_rep.pt missing")
def test_afx_rep_real_forward() -> None:
    emb = AFxRepEmbedding(CKPT)
    assert emb.using_fallback is False
    audio = make_synthetic_clip(seconds=1.0, kind="mix", seed=0)
    vec = emb.embed(audio, 44100)
    assert vec.ndim == 1
    assert vec.shape[0] == 1024  # mid+side concat
    assert np.isfinite(vec).all()


def test_afx_rep_fallback_without_ckpt(tmp_path: Path) -> None:
    emb = get_embedding_backend("afx_rep", checkpoint=tmp_path / "missing.pt")
    audio = make_synthetic_clip(seconds=0.3, kind="sine", seed=1)
    vec = emb.embed(audio, 44100)
    assert vec.ndim == 1
    assert np.isfinite(vec).all()
