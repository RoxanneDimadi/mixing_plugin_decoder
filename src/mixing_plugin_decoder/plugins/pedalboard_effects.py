"""Pedalboard built-in effects used for unit and quick tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    Phaser,
    Reverb,
)

BUILTIN_EFFECTS: dict[str, type] = {
    "gain": Gain,
    "compressor": Compressor,
    "reverb": Reverb,
    "distortion": Distortion,
    "delay": Delay,
    "chorus": Chorus,
    "phaser": Phaser,
    "lowpass": LowpassFilter,
    "highpass": HighpassFilter,
    "peak_eq": PeakFilter,
    "low_shelf": LowShelfFilter,
    "high_shelf": HighShelfFilter,
}


class Saturation:
    """Tube-style soft clipping: asymmetric, so it adds even harmonics.

    Quiet passages keep their level and only peaks are rounded off. Pedalboard's
    ``Distortion`` is a symmetric tanh (odd harmonics) that also gets louder with drive.
    """

    BIAS = 0.5

    def __init__(self, drive_db: float = 12.0) -> None:
        self.drive_db = float(drive_db)

    def __call__(
        self, audio: NDArray[np.floating], sample_rate: float
    ) -> NDArray[np.float32]:
        gain = 10 ** (self.drive_db / 20)
        rest = np.tanh(self.BIAS)
        x = np.asarray(audio, dtype=np.float32)
        y = (np.tanh(gain * x + self.BIAS) - rest) / (gain * (1 - rest**2))
        # Asymmetry leaves an offset, which real units block at the output.
        return HighpassFilter(10.0)(y.astype(np.float32), sample_rate)


# Effects pedalboard does not ship. They cannot join a ``Pedalboard``, so the chain
# runs them between boards.
CUSTOM_EFFECTS: dict[str, type] = {"saturation": Saturation}

# Parameters that cannot be read from audio even in principle, so they are not scored.
# Everything else is scored: a parameter that is merely hard to recover is an estimator
# failure, and hiding it here would hide the failure. Keep in sync with
# native/core/include/mpd/NonIdentifiable.hpp.
NON_IDENTIFIABLE_HINTS: dict[str, set[str]] = {
    "reverb": {"freeze_mode"},  # on/off switch, pinned off (see FIXED_PARAMS)
}

# Parameters held at one value when sampling training data and when searching.
# freeze_mode >= 0.5 freezes the reverb tank, after which room_size, damping,
# wet_level and width no longer do anything. Sampling it uniformly spoils half the data.
FIXED_PARAMS: dict[str, dict[str, float]] = {
    "reverb": {"freeze_mode": 0.0},
}

# Parameters whose audible effect follows ratios rather than differences. They are
# sampled, searched and scored on a log axis: 1 ms -> 10 ms of attack matters as much
# as 10 ms -> 100 ms, while a linear axis puts 90% of the samples above 10 ms.
LOG_SCALED_PARAMS: set[str] = {
    "ratio",
    "attack_ms",
    "release_ms",
    "cutoff_frequency_hz",
    "rate_hz",
    "q",
}


def build_pedalboard_effect(name: str, params: dict[str, Any] | None = None) -> Any:
    """Instantiate a pedalboard built-in by short name."""
    key = name.lower().strip()
    effects = {**BUILTIN_EFFECTS, **CUSTOM_EFFECTS}
    if key not in effects:
        raise KeyError(
            f"Unknown pedalboard effect {name!r}. "
            f"Known: {sorted(effects)}"
        )
    cls = effects[key]
    return cls(**(params or {}))


def default_param_ranges(name: str) -> dict[str, tuple[float, float]]:
    """Normalized-friendly native ranges for common built-ins."""
    key = name.lower().strip()
    ranges: dict[str, dict[str, tuple[float, float]]] = {
        "gain": {"gain_db": (-24.0, 24.0)},
        "compressor": {
            "threshold_db": (-40.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.1, 100.0),
            "release_ms": (10.0, 500.0),
        },
        "reverb": {
            "room_size": (0.0, 1.0),
            "damping": (0.0, 1.0),
            "wet_level": (0.0, 1.0),
            "dry_level": (0.0, 1.0),
            "width": (0.0, 1.0),
            "freeze_mode": (0.0, 1.0),
        },
        "distortion": {"drive_db": (0.0, 40.0)},
        "saturation": {"drive_db": (0.0, 36.0)},
        "low_shelf": {
            "cutoff_frequency_hz": (40.0, 800.0),
            "gain_db": (-12.0, 12.0),
        },
        "high_shelf": {
            "cutoff_frequency_hz": (1000.0, 16000.0),
            "gain_db": (-12.0, 12.0),
        },
        "delay": {
            "delay_seconds": (0.0, 1.0),
            "feedback": (0.0, 0.95),
            "mix": (0.0, 1.0),
        },
        "chorus": {
            "rate_hz": (0.1, 5.0),
            "depth": (0.0, 1.0),
            "mix": (0.0, 1.0),
        },
        "phaser": {
            "rate_hz": (0.1, 5.0),
            "depth": (0.0, 1.0),
            "feedback": (0.0, 0.95),
            "mix": (0.0, 1.0),
        },
        "lowpass": {"cutoff_frequency_hz": (200.0, 18000.0)},
        "highpass": {"cutoff_frequency_hz": (20.0, 5000.0)},
        "peak_eq": {
            "cutoff_frequency_hz": (80.0, 12000.0),
            "gain_db": (-12.0, 12.0),
            "q": (0.1, 10.0),
        },
    }
    if key not in ranges:
        raise KeyError(f"No default ranges for effect {name!r}")
    return ranges[key]


def make_board(effect_names: list[str]) -> Pedalboard:
    board = Pedalboard()
    for name in effect_names:
        board.append(build_pedalboard_effect(name))
    return board
