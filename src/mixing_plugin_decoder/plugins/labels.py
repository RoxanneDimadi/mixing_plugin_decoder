"""Plain names and units for effects and their settings."""

from __future__ import annotations

EFFECT_LABELS = {
    "highpass": "High-pass filter",
    "lowpass": "Low-pass filter",
    "low_shelf": "EQ low shelf",
    "peak_eq": "EQ bell",
    "high_shelf": "EQ high shelf",
}
_PARAM_LABELS = {
    "cutoff_frequency_hz": "frequency",
    "delay_seconds": "time",
    "q": "Q",
}


def effect_label(name: str) -> str:
    return EFFECT_LABELS.get(name, name.replace("_", " ").capitalize())


def param_label(effect: str, key: str) -> str:
    short = key
    for unit in ("_db", "_ms", "_hz"):
        short = short.removesuffix(unit)
    return f"{effect_label(effect)}: {_PARAM_LABELS.get(key, short.replace('_', ' '))}"


def format_value(key: str, value: float) -> str:
    """The setting as a plugin would show it."""
    if key == "rate_hz":
        return f"{value:.2f} Hz"
    if key.endswith("_hz"):
        return f"{value / 1000:.2f} kHz" if value >= 1000 else f"{value:.0f} Hz"
    if key.endswith("_db"):
        signed = key == "gain_db"
        return f"{value:+.1f} dB" if signed else f"{value:.1f} dB"
    if key.endswith("_ms"):
        return f"{value:.1f} ms"
    if key == "delay_seconds":
        return f"{value * 1000:.0f} ms"
    if key == "ratio":
        return f"{value:.1f}:1"
    if key == "q":
        return f"{value:.2f}"
    return f"{100 * value:.0f}%"
