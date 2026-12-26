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
    """Generate a mono float32 clip (sine, noise, or mix).

    These are steady test tones. They have no onsets, gaps or level changes, so they
    cannot reveal compressor timing or reverb decay: use ``make_music_clip`` for
    training and evaluation.
    """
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


def make_music_clip(
    group_seed: int,
    clip_seed: int,
    seconds: float = 5.0,
    sample_rate: int = 44100,
) -> NDArray[np.float32]:
    """Stereo clip of varied notes, hits and rests.

    ``group_seed`` fixes the "instrument" (timbre, envelope, density, stereo spread),
    ``clip_seed`` the performance. Clips that share a group belong in the same split.
    """
    voice = np.random.default_rng([group_seed, 1])
    play = np.random.default_rng([group_seed, clip_seed, 2])
    n = int(seconds * sample_rate)
    out = np.zeros((2, n), dtype=np.float64)

    percussive = voice.random() < 0.4
    n_harmonics = int(voice.integers(1, 14))
    tilt = voice.uniform(0.6, 2.2)
    harmonic_gain = voice.uniform(0.3, 1.0, n_harmonics) / (
        np.arange(1, n_harmonics + 1) ** tilt
    )
    noise_mix = voice.uniform(0.3, 1.0) if percussive else voice.uniform(0.0, 0.15)
    attack = 10 ** voice.uniform(-3.3, -1.3)
    decay = 10 ** (voice.uniform(-1.6, -0.5) if percussive else voice.uniform(-0.8, 0.5))
    base_hz = 55.0 * 2 ** voice.uniform(0.0, 3.5)
    step = voice.uniform(0.12, 0.7)
    rest_probability = voice.uniform(0.1, 0.5)
    dynamics_db = voice.uniform(3.0, 24.0)
    spread = voice.uniform(0.0, 0.9)

    t = 0.0
    while t < seconds:
        gap = step * float(play.choice([0.5, 1.0, 1.0, 2.0]))
        if play.random() >= rest_probability:
            start = int(t * sample_rate)
            length = min(n - start, int(min(decay * 5, 3.0) * sample_rate))
            if length > 64:
                time = np.arange(length) / sample_rate
                freq = base_hz * 2 ** (int(play.integers(0, 25)) / 12)
                tone = np.zeros(length)
                for k, gain in enumerate(harmonic_gain, start=1):
                    if k * freq < 0.45 * sample_rate:
                        phase = play.uniform(0, 2 * np.pi)
                        tone += gain * np.sin(2 * np.pi * k * freq * time + phase)
                noise = play.standard_normal(length)
                body = (1 - noise_mix) * tone + noise_mix * noise
                envelope = np.minimum(time / attack, 1.0) * np.exp(-time / decay)
                fade = min(length, 256)
                envelope[-fade:] *= np.linspace(1.0, 0.0, fade)
                level = 10 ** (-play.uniform(0.0, dynamics_db) / 20)
                pan = 0.5 + 0.5 * spread * play.uniform(-1.0, 1.0)
                note = level * envelope * body
                out[0, start : start + length] += np.sqrt(1 - pan) * note
                out[1, start : start + length] += np.sqrt(pan) * note
        t += gap
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.5 / peak
    return out.astype(np.float32)
