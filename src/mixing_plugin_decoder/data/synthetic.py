"""Synthetic audio for unit tests and quick runs (no external datasets)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def make_synthetic_clip(
    seconds: float = 1.0,
    sample_rate: int = 44100,
    kind: str = "sine",
    freq_hz: float = 440.0,
    seed: int | None = 0,
) -> NDArray[np.float32]:
    """Generate a mono float32 clip (sine, noise, or mix)."""
    n = int(seconds * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed)
    if kind == "sine":
        audio = 0.2 * np.sin(2 * np.pi * freq_hz * t)
    elif kind == "noise":
        audio = 0.05 * rng.standard_normal(n)
    elif kind == "mix":
        audio = 0.15 * np.sin(2 * np.pi * freq_hz * t) + 0.03 * rng.standard_normal(
            n
        )
    else:
        raise ValueError(f"Unknown kind {kind!r}")
    return audio.astype(np.float32)
