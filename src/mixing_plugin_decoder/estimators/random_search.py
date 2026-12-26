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
    x0: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.float64], float, list[float]]:
    rng = np.random.default_rng(seed)
    if x0 is not None:
        best_vec = np.clip(np.asarray(x0, dtype=np.float64).ravel(), 0.0, 1.0)
        if best_vec.size != dim:
            raise ValueError(f"x0 size {best_vec.size} != dim {dim}")
    else:
        best_vec = rng.random(dim)
    best_loss = float(objective(best_vec))
    history = [best_loss]
    # Local jitter around warm-start, plus some global samples.
    for i in range(max(0, budget - 1)):
        if x0 is not None and i % 2 == 0:
            cand = np.clip(best_vec + rng.normal(0.0, 0.08, size=dim), 0.0, 1.0)
        else:
            cand = rng.random(dim)
        loss = float(objective(cand))
        history.append(loss)
        if loss < best_loss:
            best_loss = loss
            best_vec = cand
    return np.asarray(best_vec, dtype=np.float64), best_loss, history
