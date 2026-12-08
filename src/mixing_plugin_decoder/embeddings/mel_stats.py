"""Mel-spectrogram statistics baseline (always available)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class MelStatsEmbedding:
    """Lightweight effects-sensitive baseline without external checkpoints."""

    name = "mel_stats"

    def __init__(
        self,
        n_mels: int = 64,
        n_fft: int = 1024,
        hop: int = 256,
        include_fx_cues: bool = True,
    ) -> None:
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop = hop
        self.include_fx_cues = include_fx_cues

    def embed(
        self, audio: NDArray[np.floating], sample_rate: int
    ) -> NDArray[np.float32]:
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim > 1:
            x = np.mean(x, axis=0)
        # Simple magnitude STFT + mel-ish triangular bank via log-spaced bins.
        if x.size < self.n_fft:
            x = np.pad(x, (0, self.n_fft - x.size))
        window = np.hanning(self.n_fft)
        frames = []
        for start in range(0, max(1, x.size - self.n_fft + 1), self.hop):
            frame = x[start : start + self.n_fft] * window
            spec = np.abs(np.fft.rfft(frame))
            frames.append(spec)
        if not frames:
            frames = [np.abs(np.fft.rfft(x[: self.n_fft] * window))]
        mag = np.stack(frames, axis=0)
        # Aggregate into n_mels bands by equal log-frequency grouping.
        n_bins = mag.shape[1]
        edges = np.unique(
            np.geomspace(1, n_bins, num=self.n_mels + 1).astype(int)
        )
        if edges[-1] < n_bins:
            edges = np.append(edges, n_bins)
        bands = []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            if hi <= lo:
                continue
            bands.append(mag[:, lo:hi].mean(axis=1))
        band = np.stack(bands, axis=1)
        log_band = np.log1p(band)
        stats = np.concatenate(
            [
                log_band.mean(axis=0),
                log_band.std(axis=0),
                np.percentile(log_band, [10, 50, 90], axis=0).ravel(),
            ]
        )
        # Include crude sample-rate cue so identical clips at different rates differ.
        extras = [sample_rate / 100_000.0]
        if self.include_fx_cues:
            # Crest / RMS / spectral flux / high-frequency energy — cheap FX cues
            # for compression, distortion, and filtering without external weights.
            peak = float(np.max(np.abs(x)) + 1e-12)
            rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
            crest = peak / rms
            flux = float(np.mean(np.abs(np.diff(mag, axis=0)))) if mag.shape[0] > 1 else 0.0
            hf = float(mag[:, mag.shape[1] // 2 :].mean())
            lf = float(mag[:, : max(1, mag.shape[1] // 8)].mean())
            extras.extend([crest, rms, flux, hf / (lf + 1e-12), hf, lf])
        stats = np.concatenate([stats, np.asarray(extras, dtype=np.float64)])
        return stats.astype(np.float32)
