"""Render dry/wet pairs with logged true parameters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from numpy.typing import NDArray

from mixing_plugin_decoder.data.aalto import discover_aalto_pairs
from mixing_plugin_decoder.data.musdb import STEM_NAMES, discover_musdb
from mixing_plugin_decoder.data.quality import run_data_quality_checks
from mixing_plugin_decoder.data.synthetic import make_music_clip
from mixing_plugin_decoder.plugins.chain import PluginChain, chain_from_config


def render_pair(
    dry: NDArray[np.floating],
    chain: PluginChain,
    sample_rate: int,
    params: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float32], dict[str, float]]:
    rng = rng or np.random.default_rng()
    true_params = params if params is not None else chain.sample_random_params(rng, dry)
    wet = chain.render(dry, sample_rate=sample_rate, params=true_params)
    return wet, true_params


def _attach_quality(frame: pd.DataFrame) -> pd.DataFrame:
    report = run_data_quality_checks(
        frame,
        param_cols=[c for c in frame.columns if c.startswith("param::")],
    )
    frame.attrs["data_quality"] = report.to_dict()
    return frame


def _row_from_pair(
    *,
    song_id: str,
    clip_id: str,
    dry: NDArray[np.floating],
    wet: NDArray[np.floating],
    sample_rate: int,
    chain: PluginChain | None,
    params: dict[str, float] | None,
    dry_path: str | None = None,
    wet_path: str | None = None,
    source: str = "synthetic",
    split: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "song_id": song_id,
        "clip_id": clip_id,
        "source": source,
        "sample_rate": sample_rate,
        "n_samples": int(dry.shape[-1]),
        "dry_rms": float(np.sqrt(np.mean(np.square(dry)))),
        "wet_rms": float(np.sqrt(np.mean(np.square(wet)))),
    }
    if split is not None:
        row["split"] = split
    if dry_path is not None:
        row["dry_path"] = dry_path
    if wet_path is not None:
        row["wet_path"] = wet_path
    if chain is not None and params is not None:
        norm = chain.normalize(params)
        for name, value in zip(chain.param_names(), norm, strict=True):
            row[f"param::{name}"] = float(value)
    return row


def render_synthetic_dataset(
    chain: PluginChain,
    song_ids: list[str],
    clips_per_song: int = 2,
    seconds: float = 1.0,
    sample_rate: int = 44100,
    seed: int = 0,
) -> pd.DataFrame:
    """In-memory metadata table for synthetic pairs (audio kept out of git)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for song_i, song in enumerate(song_ids):
        group_seed = seed * 1_000_003 + song_i
        for clip_i in range(clips_per_song):
            dry = make_music_clip(
                group_seed, int(rng.integers(1 << 31)), seconds, sample_rate
            )
            wet, params = render_pair(dry, chain, sample_rate, rng=rng)
            rows.append(
                _row_from_pair(
                    song_id=song,
                    clip_id=f"{song}_{clip_i}",
                    dry=dry,
                    wet=wet,
                    sample_rate=sample_rate,
                    chain=chain,
                    params=params,
                    source="synthetic",
                )
            )
    return _attach_quality(pd.DataFrame(rows))


def render_musdb_dataset(
    chain: PluginChain,
    data_root: str | Path,
    *,
    clips_per_song: int = 2,
    seconds: float = 4.0,
    sample_rate: int = 44100,
    seed: int = 0,
    stem: str = "stems",
    splits: tuple[str, ...] = ("train", "test"),
    limit_songs: int | None = None,
    write_audio_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Render pedalboard FX onto MUSDB audio; optionally write WAV pairs.

    ``stem="stems"`` cycles through the isolated drums, bass, other and vocals. A
    ``mixture`` already carries the mix engineer's compression and reverb, so it is
    not a dry signal.
    """
    tracks = discover_musdb(data_root, splits=splits)
    if limit_songs is not None:
        tracks = tracks[:limit_songs]
    rng = np.random.default_rng(seed)
    audio_dir = Path(write_audio_dir) if write_audio_dir else None
    if audio_dir is not None:
        audio_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for track in tracks:
        info_sr = sample_rate
        for clip_i in range(clips_per_song):
            source = STEM_NAMES[1 + clip_i % 4] if stem == "stems" else stem
            duration = float(sf.info(str(track.stem_path(source))).duration)
            start = float(rng.uniform(0, max(0.0, duration - seconds)))
            dry, info_sr = track.load(
                source,
                start_sec=start,
                duration_sec=seconds,
                mono=False,
                target_sr=sample_rate,
            )
            wet, params = render_pair(dry, chain, info_sr, rng=rng)
            dry_path = wet_path = None
            clip_id = f"{track.song_id}_{clip_i}"
            if audio_dir is not None:
                dry_path = str(audio_dir / f"{clip_id}_dry.wav")
                wet_path = str(audio_dir / f"{clip_id}_wet.wav")
                _write_wav(dry_path, dry, info_sr)
                _write_wav(wet_path, wet, info_sr)
            rows.append(
                _row_from_pair(
                    song_id=track.song_id,
                    clip_id=clip_id,
                    dry=dry,
                    wet=wet,
                    sample_rate=info_sr,
                    chain=chain,
                    params=params,
                    dry_path=dry_path,
                    wet_path=wet_path,
                    source="musdb",
                    split=track.split,
                )
            )
    return _attach_quality(pd.DataFrame(rows))


def render_aalto_dataset(
    data_root: str | Path,
    *,
    chain: PluginChain | None = None,
    sample_rate: int = 44100,
    limit: int | None = None,
    splits: tuple[str, ...] = ("train", "val", "test"),
    apply_chain: bool = False,
    seed: int = 0,
    write_audio_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Build a manifest from Aalto dry/wet tape pairs.

    By default the wet tape capture is the target (no synthetic FX). Pass
    ``apply_chain=True`` to also render a known pedalboard chain on the dry
    input (for supervised param recovery experiments).
    """
    pairs = discover_aalto_pairs(data_root, splits=splits, limit=limit)
    rng = np.random.default_rng(seed)
    audio_dir = Path(write_audio_dir) if write_audio_dir else None
    if audio_dir is not None:
        audio_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for pair in pairs:
        dry, sr = pair.load_dry(mono=False, target_sr=sample_rate)
        if apply_chain:
            if chain is None:
                raise ValueError("apply_chain=True requires a PluginChain")
            wet, params = render_pair(dry, chain, sr, rng=rng)
            used_chain, used_params = chain, params
        else:
            wet, _ = pair.load_wet(mono=False, target_sr=sample_rate)
            # Align lengths if needed.
            n = min(dry.shape[-1], wet.shape[-1])
            dry = dry[..., :n]
            wet = wet[..., :n]
            used_chain, used_params = None, None
        dry_path = str(pair.dry_path)
        wet_path = str(pair.wet_path)
        if audio_dir is not None and apply_chain:
            dry_path = str(audio_dir / f"{pair.clip_id}_dry.wav")
            wet_path = str(audio_dir / f"{pair.clip_id}_wet.wav")
            _write_wav(dry_path, dry, sr)
            _write_wav(wet_path, wet, sr)
        row = _row_from_pair(
            song_id=pair.song_id or pair.clip_id,
            clip_id=pair.clip_id,
            dry=dry,
            wet=wet,
            sample_rate=sr,
            chain=used_chain,
            params=used_params,
            dry_path=dry_path,
            wet_path=wet_path,
            source="aalto",
            split=pair.split,
        )
        if pair.condition:
            row["tape_config"] = pair.condition
        rows.append(row)
    return _attach_quality(pd.DataFrame(rows))


def write_render_manifest(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def chain_from_yaml_plugins(plugins: list[dict[str, Any]]) -> PluginChain:
    return chain_from_config(plugins)


def _write_wav(path: str | Path, audio: NDArray[np.floating], sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2:
        x = x.T  # soundfile wants (samples, channels)
    sf.write(str(path), x, sample_rate)

