"""Measurements that tell a whole strip of effects apart, from an aligned dry/wet pair.

``paired_features`` covers compression and reverb. This adds what the other effects
leave behind:

* EQ and filters: the dry-to-wet frequency response, in fine bands;
* distortion and saturation: the part of the output no linear filter explains, and the
  shape of the output against the filtered input, separately for each polarity;
* delay: the position and height of peaks in the impulse response;
* chorus and phaser: how fast each band's gain swings.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft, rfft
from scipy.ndimage import median_filter

from mixing_plugin_decoder.data.pool import to_stereo
from mixing_plugin_decoder.embeddings.paired import paired_features

STRIP_FEATURE_VERSION = "strip_v1"

_EDGES_HZ = np.geomspace(30, 18000, 41)
_RATES_HZ = np.geomspace(0.25, 10, 20)
_SHAPE_LEVELS = np.geomspace(0.02, 1.0, 10)
_ECHO_MS = (40, 850)


def _spectra(x: NDArray, size: int, hop: int) -> NDArray:
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    return rfft(frames * np.hanning(size).astype(np.float32), axis=1)


def _bands(power: NDArray, sample_rate: int, size: int) -> NDArray:
    """Sum over log-spaced bands along the last axis; narrow ones share a bin."""
    lo = np.clip((_EDGES_HZ[:-1] * size / sample_rate).astype(int), 1, size // 2 - 1)
    hi = np.maximum((_EDGES_HZ[1:] * size / sample_rate).astype(int), lo + 1)
    total = np.concatenate(
        [np.zeros((*power.shape[:-1], 1)), np.cumsum(power, axis=-1, dtype=np.float64)], -1
    )
    return (total[..., hi] - total[..., lo]) / (hi - lo)


def band_levels(x: NDArray[np.floating], sample_rate: int) -> NDArray[np.float64]:
    """Long-term level in dB of a mono signal in each band."""
    size = 4096
    if x.size < size:
        x = np.pad(x, (0, size - x.size))
    # No window at the very start would hide a click placed there, so pad in front.
    x = np.concatenate([np.zeros(size // 2, x.dtype), x])
    power = np.sum(np.abs(_spectra(x, size, size // 2)) ** 2, axis=0)
    return 10 * np.log10(_bands(power, sample_rate, size) + 1e-12)


def _log_ratio(a: NDArray, b: NDArray, floor: float) -> NDArray:
    return np.clip(10 * np.log10((a + floor) / (b + floor)), -60, 60)


def _linear_part(d: NDArray, w: NDArray, sample_rate: int) -> list[NDArray]:
    """Response, coherence and the static curve left after the best linear filter."""
    size, hop = 4096, 2048
    sd, sw = _spectra(d, size, hop), _spectra(w, size, hop)
    pd, pw = np.abs(sd) ** 2, np.abs(sw) ** 2
    cross = np.sum(np.conj(sd) * sw, axis=0)
    auto_d, auto_w = pd.sum(axis=0), pw.sum(axis=0)
    ridge = 1e-6 * float(auto_d.max()) + 1e-12
    response = cross / (auto_d + ridge)

    band_d, band_w = _bands(auto_d, sample_rate, size), _bands(auto_w, sample_rate, size)
    explained = _bands(np.abs(response) ** 2 * auto_d, sample_rate, size)
    level = 10 * np.log10(band_d + 1e-12)
    level = np.clip(level - level.max(), -80, 0)
    # Energy where the dry clip has almost none is new: harmonics, not EQ.
    floor = 1e-7 * float(band_d.max()) + 1e-12
    parts = [
        _log_ratio(band_w, band_d, floor),
        _log_ratio(explained, band_d, floor),
        np.clip(explained / (band_w + 1e-12), 0, 1),
        level,
    ]

    # Loud and quiet frames pass through the same EQ, but not the same distortion.
    loud = pd.sum(axis=1)
    order = np.argsort(loud)
    third = max(1, len(order) // 3)
    for pick in (order[third : 2 * third], order[-third:]):
        parts.append(
            _log_ratio(
                _bands(pw[pick].sum(axis=0), sample_rate, size),
                _bands(pd[pick].sum(axis=0), sample_rate, size),
                floor,
            )
        )

    # Causal-ish short filter from the response, applied to the dry clip.
    ir = irfft(response, size)
    ir = np.concatenate([ir[-256:], ir[:1024]]).astype(np.float32)
    n = d.size + ir.size
    nfft = 1 << int(np.ceil(np.log2(n)))
    predicted = irfft(rfft(d, nfft) * rfft(ir, nfft), nfft)[256 : 256 + d.size]
    scale = float(np.percentile(np.abs(predicted), 99.9)) + 1e-9
    x, y = predicted / scale, w / scale
    curve = []
    for sign in (1, -1):
        which = np.digitize(sign * x, _SHAPE_LEVELS)
        for b in range(1, _SHAPE_LEVELS.size):
            hit = which == b
            ok = np.count_nonzero(hit) >= 20
            curve.append(float(np.mean(y[hit]) / np.mean(x[hit])) if ok else 1.0)
    residual = w - predicted
    parts.append(np.clip(curve, -4, 4))
    parts.append(
        [
            10 * np.log10((np.mean(residual**2) + 1e-12) / (np.mean(w**2) + 1e-12)),
            20 * np.log10(np.max(np.abs(d)) / (np.sqrt(np.mean(d**2)) + 1e-9) + 1e-6),
            20 * np.log10(np.max(np.abs(w)) / (np.sqrt(np.mean(w**2)) + 1e-9) + 1e-6),
            np.mean(d**3) / (np.mean(d**2) ** 1.5 + 1e-12),
            np.mean(w**3) / (np.mean(w**2) ** 1.5 + 1e-12),
        ]
    )
    return parts


def echo_peaks(
    dry: NDArray[np.floating], wet: NDArray[np.floating], sample_rate: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """(times in s, heights in dB) of the three clearest echoes, and the whole curve."""
    d, w = dry - dry.mean(), wet - wet.mean()
    n = min(d.size, w.size)
    # Long enough to hold the slowest echo even when the clip is shorter than that.
    nfft = 1 << int(np.ceil(np.log2(max(2 * n, 2 * sample_rate))))
    sd, sw = rfft(d[:n], nfft), rfft(w[:n], nfft)
    power = np.abs(sd) ** 2
    ir = irfft(np.conj(sd) * sw / (power + 0.02 * power.mean() + 1e-12), nfft)
    step = max(1, sample_rate // 1000)
    count = _ECHO_MS[1] + 60
    envelope = np.abs(ir[: count * step]).reshape(count, step).max(axis=1)
    background = median_filter(envelope, 41) + 1e-3 * float(envelope[:20].max()) + 1e-9
    curve = 20 * np.log10(envelope / background + 1e-6)
    curve[: _ECHO_MS[0]] = -20
    curve[_ECHO_MS[1] :] = -20
    curve = np.maximum(curve, -20)
    left, times, heights = curve.copy(), [], []
    for _ in range(3):
        at = int(np.argmax(left))
        fine = ir[at * step : (at + 1) * step]
        times.append((at * step + int(np.argmax(np.abs(fine)))) / sample_rate)
        heights.append(left[at])
        left[max(0, at - 5) : at + 6] = -20
    return np.array(times), np.array(heights), curve


def _swings(d: NDArray, w: NDArray, sample_rate: int) -> list[NDArray]:
    """Spectrum over time of each band's gain, with and without the overall gain."""
    size, hop = 2048, 512
    pd = _bands(np.abs(_spectra(d, size, hop)) ** 2, sample_rate, size)
    pw = _bands(np.abs(_spectra(w, size, hop)) ** 2, sample_rate, size)
    usable = pd > 1e-5 * pd.max()
    gain = _log_ratio(pw, pd, 1e-7 * float(pd.max()) + 1e-12)
    gain = np.where(usable, gain, np.nan)
    enough = usable.mean(axis=0) > 0.3
    if enough.sum() < 3:
        return [np.zeros(2 * _RATES_HZ.size + 2)]
    gain = gain[:, enough]
    gain = np.nan_to_num(np.clip(gain - np.nanmedian(gain, axis=0), -20, 20))
    common = gain.mean(axis=1, keepdims=True)
    t = np.arange(gain.shape[0]) * hop / sample_rate
    kernel = np.exp(-2j * np.pi * _RATES_HZ[:, None] * t) * np.hanning(t.size)
    kernel /= t.size
    out = []
    for g in (common, gain - common):
        out.append(np.log10(np.sqrt(np.mean(np.abs(kernel @ g) ** 2, axis=1)) + 1e-3))
    out.append([float(common.std()), float((gain - common).std())])
    return out


def strip_features(
    dry: NDArray[np.floating],
    wet: NDArray[np.floating],
    sample_rate: int,
    *,
    warmup: int = 0,
) -> NDArray[np.float32]:
    d2, w2 = to_stereo(dry), to_stereo(wet)
    n = min(d2.shape[1], w2.shape[1])
    if n - warmup < sample_rate // 4:
        warmup = 0
    base = paired_features(d2, w2, sample_rate, warmup=warmup)
    d, w = d2[:, warmup:n].mean(axis=0), w2[:, warmup:n].mean(axis=0)
    short = 4096 - d.size
    if short > 0:
        d, w = np.pad(d, (0, short)), np.pad(w, (0, short))
    times, heights, curve = echo_peaks(d, w, sample_rate)
    echo = curve[_ECHO_MS[0] : _ECHO_MS[1]].reshape(-1, 27).max(axis=1)
    # A repeating echo shows up again at twice and three times its delay.
    repeats = [
        curve[max(0, k * int(times[0] * 1000) - 2) : k * int(times[0] * 1000) + 3]
        for k in (2, 3)
    ]
    parts = [
        base,
        *_linear_part(d, w, sample_rate),
        np.log(np.maximum(times, 1e-3)),
        times,
        heights,
        echo,
        [float(r.max()) if r.size else -20.0 for r in repeats],
        *_swings(d, w, sample_rate),
    ]
    out = np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
