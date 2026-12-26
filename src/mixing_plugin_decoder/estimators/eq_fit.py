"""Read EQ settings off the difference between two spectra.

A search has to stumble on the right frequency before the gain means anything. The
long-term spectrum shows both at once, so EQ moves start from the best matching curve.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.strip_features import band_levels
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec

EQ_EFFECTS = ("highpass", "low_shelf", "peak_eq", "high_shelf", "lowpass")
_STEPS = {
    "cutoff_frequency_hz": np.linspace(0, 1, 20),
    "gain_db": np.array([0.0, 0.12, 0.25, 0.37, 0.63, 0.75, 0.88, 1.0]),
    "q": np.array([0.1, 0.4, 0.75]),
}


@lru_cache(maxsize=16)
def _curves(
    name: str, ranges: tuple[tuple[str, float, float], ...], sample_rate: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(search-space settings, response in dB per band) over a grid for one effect."""
    chain = PluginChain(
        [PluginSpec(name, param_ranges={k: (lo, hi) for k, lo, hi in ranges})]
    )
    click = np.zeros((1, sample_rate // 2), np.float32)
    click[0, 0] = 0.5
    flat = band_levels(click[0], sample_rate)
    settings = np.array(list(product(*(_STEPS[k] for k, _, _ in ranges))))
    curves = [
        band_levels(chain.render(click, sample_rate, chain.from_search(z))[0], sample_rate)
        - flat
        for z in settings
    ]
    return settings, np.array(curves)


def fit_eq(
    plugin: PluginSpec,
    difference_db: NDArray[np.floating],
    weight: NDArray[np.floating],
    sample_rate: int,
) -> tuple[NDArray[np.float64], float]:
    """(search-space settings, share of the difference explained) for one EQ effect."""
    ranges = tuple((k, lo, hi) for k, (lo, hi) in plugin.resolved_ranges().items())
    settings, curves = _curves(plugin.name, ranges, sample_rate)
    left = np.abs(curves - difference_db) @ weight
    before = float(np.abs(difference_db) @ weight) + 1e-9
    best = int(np.argmin(left))
    return settings[best], 1 - float(left[best]) / before
