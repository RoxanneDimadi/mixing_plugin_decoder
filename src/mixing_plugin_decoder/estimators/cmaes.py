"""CMA-ES black-box optimizer over the unit hypercube."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


def cmaes_minimize(
    objective: Callable[[NDArray[np.floating]], float],
    dim: int,
    budget: int = 64,
    seed: int = 0,
) -> tuple[NDArray[np.float64], float, list[float]]:
    """Minimize objective(x) for x in [0, 1]^dim using CMA-ES when available."""
    try:
        import cma
    except ImportError:
        # Fallback: random search with same budget.
        from mixing_plugin_decoder.estimators.random_search import random_search

        return random_search(objective, dim=dim, budget=budget, seed=seed)

    rng_seed = seed
    x0 = np.full(dim, 0.5)
    sigma0 = 0.25
    opts = {
        "bounds": [0.0, 1.0],
        "maxfevals": budget,
        "verbose": -9,
        "seed": rng_seed,
    }
    history: list[float] = []

    def _wrapped(x: list[float] | NDArray[np.floating]) -> float:
        vec = np.asarray(x, dtype=np.float64)
        loss = float(objective(vec))
        history.append(loss)
        return loss

    result = cma.fmin(_wrapped, x0.tolist(), sigma0, options=opts)
    best = np.clip(np.asarray(result[0], dtype=np.float64), 0.0, 1.0)
    best_loss = float(result[1])
    return best, best_loss, history
