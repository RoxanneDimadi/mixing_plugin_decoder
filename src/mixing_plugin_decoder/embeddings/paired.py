"""Features computed from a dry clip and its processed version together.

A generic embedding of each clip mostly describes the *music*. With both sides of the
pair available, the processing can be measured directly:

* gain against input level is the compressor's static curve (threshold, ratio);
* gain in the moments after onsets and offsets is its timing (attack, release);
* the dry-to-wet impulse response holds the direct level and the reverb's level,
  decay per band (room size, damping) and mid-to-side spill (width).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft, rfft

FEATURE_VERSION = "paired_v1"

_FLOOR_DB = -80.0
_LEVEL_BINS = np.arange(-66.0, 3.0, 4.0)
_LAGS = np.array([-4, -2, 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80])  # x 5 ms
_IR_EDGES_MS = np.array([3, 15, 30, 45, 60, 80, 110, 150, 200, 280, 400, 560, 800, 1100])
_IR_BANDS_HZ = ((60, 500), (500, 3000), (3000, 16000))
_IR_SIZE = 1 << 17
_IR_SEGMENT = 1 << 16
_SPECTRUM_HZ = np.geomspace(50, 16000, 21)


def _db(power: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.maximum(10 * np.log10(np.asarray(power, np.float64) + 1e-12), _FLOOR_DB)


def _envelope(x: NDArray[np.floating], hop: int) -> NDArray[np.float64]:
    n = x.shape[-1] // hop
    return _db(np.mean(x[:, : n * hop].reshape(x.shape[0], n, hop) ** 2, axis=(0, 2)))


def _aligned_gain(gain: NDArray, active: NDArray, events: NDArray) -> NDArray:
    """Mean gain at fixed lags around events, relative to the clip's median gain."""
    events = events[(events + _LAGS[0] >= 0) & (events + _LAGS[-1] < gain.size)]
    if events.size == 0:
        return np.zeros(2 * _LAGS.size + 1)
    at = events[:, None] + _LAGS[None, :]
    use = active[at]
    count = use.sum(axis=0)
    mean = np.where(use, gain[at], 0.0).sum(axis=0) / np.maximum(count, 1)
    return np.concatenate([mean, count / events.size, [np.log1p(events.size)]])


def _impulse_response_db(
    source: NDArray, outputs: list[NDArray], sr: int
) -> tuple[list[NDArray], list[float]]:
    """Regularised least-squares impulse responses, as band energies over time."""
    n = source.size
    size = min(_IR_SEGMENT, n)
    starts = range(0, max(1, n - size + 1), max(1, size // 2))
    window = np.hanning(size).astype(np.float32)
    auto = 0.0
    cross = [0.0 for _ in outputs]
    for start in starts:
        s = rfft(source[start : start + size] * window, _IR_SIZE)
        auto = auto + np.abs(s) ** 2
        for i, out in enumerate(outputs):
            o = rfft(out[start : start + size] * window, _IR_SIZE)
            cross[i] = cross[i] + np.conj(s) * o
    ridge = 1e-3 * float(np.mean(auto)) + 1e-12
    freqs = np.fft.rfftfreq(_IR_SIZE, 1 / sr)
    edges = (_IR_EDGES_MS * sr / 1000).astype(int)
    direct = int(0.002 * sr)
    curves, directs = [], []
    for c in cross:
        response = c / (auto + ridge)
        rows = []
        for lo, hi in _IR_BANDS_HZ:
            ir = irfft(response * ((freqs >= lo) & (freqs < hi)), _IR_SIZE) ** 2
            cumulative = np.concatenate([[0.0], np.cumsum(ir[: edges[-1]])])
            energy = np.diff(cumulative[edges]) / np.diff(edges)
            rows.append(_db(energy * sr / 100))
            directs.append(float(_db(cumulative[direct] + ir[-direct:].sum())))
        curves.append(np.concatenate(rows))
    return curves, directs


def _band_spectrum(x: NDArray, sr: int, size: int = 2048) -> NDArray:
    n = (x.size - size) // (size // 2) + 1
    if n < 1:
        x, n = np.pad(x, (0, size - x.size)), 1
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[:: size // 2][:n]
    power = np.abs(rfft(frames * np.hanning(size).astype(np.float32), axis=1)) ** 2
    edges = np.clip((_SPECTRUM_HZ * size / sr).astype(int), 1, size // 2)
    hi = np.maximum(edges[1:], edges[:-1] + 1)
    bands = [power[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], hi, strict=True)]
    return _db(np.stack(bands, axis=1) / size)


def paired_features(
    dry: NDArray[np.floating],
    wet: NDArray[np.floating],
    sample_rate: int,
    *,
    warmup: int = 0,
) -> NDArray[np.float32]:
    """Fixed-length description of what turned ``dry`` into ``wet`` (aligned, stereo)."""
    d = np.atleast_2d(np.asarray(dry, dtype=np.float32))
    w = np.atleast_2d(np.asarray(wet, dtype=np.float32))
    d = np.repeat(d, 2, axis=0) if d.shape[0] == 1 else d
    w = np.repeat(w, 2, axis=0) if w.shape[0] == 1 else w
    n = min(d.shape[1], w.shape[1])
    if n - warmup < sample_rate // 4:
        warmup = 0
    d, w = d[:, warmup:n], w[:, warmup:n]

    hop = max(1, sample_rate // 200)
    level_in, level_out = _envelope(d, hop), _envelope(w, hop)
    gain = level_out - level_in
    active = level_in > -60.0

    which = np.digitize(level_in, _LEVEL_BINS)
    centres = np.arange(1, _LEVEL_BINS.size)
    count = np.array([np.sum(which == b) for b in centres])
    seen = count >= 3
    if seen.any():
        medians = [np.median(gain[which == b]) for b in centres[seen]]
        curve = np.interp(centres, centres[seen], medians)
    else:
        curve = np.zeros(centres.size)

    lag = 3
    rise = np.zeros_like(level_in)
    rise[lag:] = level_in[lag:] - level_in[:-lag]
    onset = np.flatnonzero((rise > 8) & (level_in > -45))
    onset = onset[np.diff(onset, prepend=-100) > 10]
    drop = np.zeros_like(level_in)
    drop[20:] = level_in[20:] - level_in[:-20]
    offset = np.flatnonzero((drop < -10) & active)
    offset = offset[np.diff(offset, prepend=-100) > 20]

    d_mid, w_mid = d.mean(axis=0), w.mean(axis=0)
    d_side, w_side = (d[0] - d[1]) / 2, (w[0] - w[1]) / 2
    curves, directs = _impulse_response_db(d_mid, [w_mid, w_side], sample_rate)

    spec_in, spec_out = _band_spectrum(d_mid, sample_rate), _band_spectrum(w_mid, sample_rate)
    change = spec_out - spec_in
    quantiles = [5, 25, 50, 75, 90, 99]

    def width(mid: NDArray, side: NDArray) -> float:
        return float(_db(np.mean(side**2)) - _db(np.mean(mid**2)))

    parts = [
        curve,
        count / max(level_in.size, 1),
        _aligned_gain(gain, active, onset),
        _aligned_gain(gain, active, offset),
        *curves,
        directs,
        np.percentile(level_in, quantiles),
        np.percentile(level_out, quantiles),
        np.percentile(gain[active] if active.any() else gain, quantiles),
        spec_in.mean(axis=0),
        np.percentile(change, [10, 50, 90], axis=0).ravel(),
        [
            20 * np.log10(float(np.max(np.abs(d))) + 1e-6),
            20 * np.log10(float(np.max(np.abs(w))) + 1e-6),
            width(d_mid, d_side),
            width(w_mid, w_side),
        ],
    ]
    out = np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
