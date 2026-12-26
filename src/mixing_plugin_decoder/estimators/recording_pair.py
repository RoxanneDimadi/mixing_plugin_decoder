"""Prepare a user's dry and processed files for estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.fft import irfft, next_fast_len, rfft

from mixing_plugin_decoder.data.pool import resample, to_stereo

# Lowest correlation at which the target counts as the dry clip processed. Unrelated
# recordings stay below it; see tests/test_recording_pair.py.
MIN_MATCH = 0.15
MODEL_SAMPLE_RATE = 44100


@dataclass
class RecordingPair:
    dry: NDArray[np.float32]
    target: NDArray[np.float32]
    sample_rate: int
    warmup: int  # leading samples that only prime the effects
    lag: int  # samples the target was late by, already corrected
    match: float  # 0-1 correlation between dry and target
    stereo_target: bool

    @property
    def aligned(self) -> bool:
        return self.match >= MIN_MATCH


def load_stereo(path: str | Path, sample_rate: int = MODEL_SAMPLE_RATE) -> NDArray:
    raw, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return resample(to_stereo(raw.T), sr, sample_rate)


def find_lag(
    dry: NDArray[np.floating], target: NDArray[np.floating], max_lag: int
) -> tuple[int, float]:
    """(delay of target behind dry, best correlation between them).

    The plain correlation says whether these are the same performance, but reverb blurs
    its peak. The delay comes from the whitened correlation, whose peak marks the direct
    sound. It is only trusted when sharp: a fully wet reverb has no direct sound, and
    its first reflection must not be mistaken for latency.
    """
    d, t = np.mean(dry, axis=0), np.mean(target, axis=0)
    size = next_fast_len(d.size + t.size, real=True)
    cross = np.conj(rfft(d, size)) * rfft(t, size)

    def around_zero(spectrum: NDArray) -> NDArray:
        corr = np.abs(irfft(spectrum, size))
        return np.concatenate([corr[-max_lag:], corr[: max_lag + 1]])

    scale = float(np.linalg.norm(d) * np.linalg.norm(t)) + 1e-12
    match = float(around_zero(cross).max()) / scale
    magnitude = np.abs(cross)
    sharp = around_zero(cross / (magnitude + 1e-3 * magnitude.mean() + 1e-20))
    best = int(np.argmax(sharp))
    at_zero = float(sharp[max_lag - 2 : max_lag + 3].max())
    trusted = sharp[best] > 0.06 and at_zero < 0.25 * sharp[best]
    return (best - max_lag if trusted else 0), match


def _liveliest_start(dry: NDArray, length: int, step: int) -> int:
    """Start of the loud window whose level moves most: notes, gaps and tails."""
    starts = np.arange(0, dry.shape[1] - length + 1, step)
    hop = 2048
    scores = []
    for start in starts:
        part = dry[:, start : start + length]
        frames = part[:, : part.shape[1] // hop * hop].reshape(2, -1, hop)
        level = 10 * np.log10(np.mean(frames**2, axis=(0, 2)) + 1e-9)
        scores.append(float(np.std(level)) + 0.5 * float(np.percentile(level, 90)))
    return int(starts[int(np.argmax(scores))])


def prepare_pair(
    dry: NDArray[np.floating],
    target: NDArray[np.floating],
    sample_rate: int = MODEL_SAMPLE_RATE,
    *,
    seconds: float = 4.0,
    warmup_seconds: float = 1.0,
) -> RecordingPair:
    """Line the files up and pick the excerpt to analyse."""
    d, t = to_stereo(dry), to_stereo(target)
    stereo = not np.allclose(t[0], t[1], atol=1e-5)
    lag, match = find_lag(d, t, min(sample_rate // 2, min(d.shape[1], t.shape[1]) // 2))
    if match >= MIN_MATCH:
        t = t[:, lag:] if lag > 0 else t
        d = d[:, -lag:] if lag < 0 else d
        n = min(d.shape[1], t.shape[1])
        d, t = d[:, :n], t[:, :n]
    warmup = int(warmup_seconds * sample_rate)
    length = int(seconds * sample_rate) + warmup
    if match >= MIN_MATCH and d.shape[1] > length:
        start = _liveliest_start(d, length, sample_rate)
        d, t = d[:, start : start + length], t[:, start : start + length]
        warmup = warmup if start > 0 else 0
    else:
        warmup = 0
        cap = 2 * length
        d, t = d[:, :cap], t[:, :cap]
    return RecordingPair(d, t, sample_rate, warmup, lag, match, stereo)
