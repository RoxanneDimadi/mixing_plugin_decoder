"""Render dry/wet pairs with logged true parameters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from mixing_plugin_decoder.data.quality import run_data_quality_checks
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip
from mixing_plugin_decoder.plugins.chain import PluginChain, chain_from_config


def render_pair(
    dry: NDArray[np.floating],
    chain: PluginChain,
    sample_rate: int,
    params: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float32], dict[str, float]]:
    rng = rng or np.random.default_rng()
    true_params = params if params is not None else chain.sample_random_params(rng)
    wet = chain.render(dry, sample_rate=sample_rate, params=true_params)
    return wet, true_params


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
    for song in song_ids:
        for clip_i in range(clips_per_song):
            dry = make_synthetic_clip(
                seconds=seconds,
                sample_rate=sample_rate,
                kind="mix",
                freq_hz=float(rng.uniform(220, 880)),
                seed=int(rng.integers(0, 1_000_000)),
            )
            wet, params = render_pair(dry, chain, sample_rate, rng=rng)
            row: dict[str, Any] = {
                "song_id": song,
                "clip_id": f"{song}_{clip_i}",
                "sample_rate": sample_rate,
                "n_samples": int(dry.shape[-1]),
                "dry_rms": float(np.sqrt(np.mean(np.square(dry)))),
                "wet_rms": float(np.sqrt(np.mean(np.square(wet)))),
            }
            norm = chain.normalize(params)
            for name, value in zip(chain.param_names(), norm, strict=True):
                row[f"param::{name}"] = float(value)
            rows.append(row)
    frame = pd.DataFrame(rows)
    report = run_data_quality_checks(
        frame,
        param_cols=[c for c in frame.columns if c.startswith("param::")],
    )
    if not report.ok:
        # Keep going for synthetic demos but attach warnings for callers.
        frame.attrs["data_quality"] = report.to_dict()
    else:
        frame.attrs["data_quality"] = report.to_dict()
    return frame


def write_render_manifest(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def chain_from_yaml_plugins(plugins: list[dict[str, Any]]) -> PluginChain:
    return chain_from_config(plugins)
