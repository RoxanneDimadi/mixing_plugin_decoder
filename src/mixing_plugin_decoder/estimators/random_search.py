"""Random-search baseline with a fixed render/eval budget."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


def random_search(
    objective: Callable[[NDArray[np.floating]], float],
    dim: int,
    budget: int = 64,
    seed: int = 0,
) -> tuple[NDArray[np.float64], float, list[float]]:
    rng = np.random.default_rng(seed)
    best_vec = rng.random(dim)
    best_loss = float(objective(best_vec))
    history = [best_loss]
    for _ in range(max(0, budget - 1)):
        cand = rng.random(dim)
        loss = float(objective(cand))
        history.append(loss)
        if loss < best_loss:
            best_loss = loss
            best_vec = cand
    return np.asarray(best_vec, dtype=np.float64), best_loss, history
