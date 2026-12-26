"""Spectral match between a re-render and its target.

When the target really is the dry clip through the chosen chain, the two line up in
time and can be compared directly. Embeddings average over time, so many different
settings score alike; they remain the right tool only when the target is a different
performance (style transfer).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.fft import rfft


class SpectralMatch:
    """Mean absolute log-magnitude difference (dB) over mid/side at three resolutions."""

    def __init__(
        self,
        target: NDArray[np.floating],
        *,
        warmup: int = 0,
        fft_sizes: tuple[int, ...] = (256, 1024, 4096),
        range_db: float = 70.0,
    ) -> None:
        self.warmup = warmup
        self.n = np.atleast_2d(target).shape[1]
        self.fft_sizes = tuple(s for s in fft_sizes if s <= self.n - warmup) or (
            max(16, self.n - warmup),
        )
        self._windows = {s: np.hanning(s).astype(np.float32) for s in self.fft_sizes}
        # Ignore anything this far below the target's loudest bin.
        raw = [self._power(target, s) for s in self.fft_sizes]
        self._floors = [float(p.max()) * 10 ** (-range_db / 10) + 1e-12 for p in raw]
        self._target = [
            np.log10(p + f) for p, f in zip(raw, self._floors, strict=True)
        ]

    def _power(self, audio: NDArray[np.floating], size: int) -> NDArray[np.float32]:
        x = np.atleast_2d(np.asarray(audio, dtype=np.float32))[:, self.warmup : self.n]
        if x.shape[0] >= 2:
            x = np.stack([(x[0] + x[1]) / 2, (x[0] - x[1]) / 2])
        frames = np.lib.stride_tricks.sliding_window_view(x, size, axis=1)
        frames = frames[:, :: size // 2] * self._windows[size]
        spec = rfft(frames, axis=-1)
        return spec.real**2 + spec.imag**2

    def distance(self, audio: NDArray[np.floating]) -> float:
        total = 0.0
        for size, floor, ref in zip(
            self.fft_sizes, self._floors, self._target, strict=True
        ):
            got = np.log10(self._power(audio, size) + floor)
            total += 10 * float(np.mean(np.abs(got - ref)))
        return total / len(self.fft_sizes)
