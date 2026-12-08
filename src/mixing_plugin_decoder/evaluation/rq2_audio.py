"""RQ2: re-rendered audio closeness metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.base import EmbeddingBackend, pairwise_distance


def multi_resolution_stft_loss(
    estimate: NDArray[np.floating],
    target: NDArray[np.floating],
    fft_sizes: tuple[int, ...] = (256, 512, 1024),
) -> float:
    x = np.asarray(estimate, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=0)
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    losses = []
    for n_fft in fft_sizes:
        hop = n_fft // 4
        window = np.hanning(n_fft)
        acc = 0.0
        count = 0
        for start in range(0, max(1, n - n_fft + 1), hop):
            xs = np.abs(np.fft.rfft(x[start : start + n_fft] * window))
            ys = np.abs(np.fft.rfft(y[start : start + n_fft] * window))
            acc += float(np.mean(np.abs(xs - ys)))
            count += 1
        losses.append(acc / max(count, 1))
    return float(np.mean(losses))


def loudness_difference_db(
    estimate: NDArray[np.floating],
    target: NDArray[np.floating],
) -> float:
    def _rms_db(a: NDArray[np.floating]) -> float:
        rms = float(np.sqrt(np.mean(np.square(np.asarray(a, dtype=np.float64)))))
        return 20.0 * np.log10(max(rms, 1e-12))

    return float(_rms_db(estimate) - _rms_db(target))


def audio_closeness(
    estimate: NDArray[np.floating],
    target: NDArray[np.floating],
    embedder: EmbeddingBackend | None = None,
    sample_rate: int = 44100,
) -> dict[str, float]:
    out = {
        "mr_stft_loss": multi_resolution_stft_loss(estimate, target),
        "loudness_diff_db": loudness_difference_db(estimate, target),
    }
    if embedder is not None:
        e1 = embedder.embed(estimate, sample_rate)
        e2 = embedder.embed(target, sample_rate)
        out["embedding_l2"] = pairwise_distance(e1, e2, metric="l2")
    return out
