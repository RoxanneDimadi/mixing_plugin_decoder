"""Optuna TPE search over normalized plugin parameters."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


def optuna_minimize(
    objective: Callable[[NDArray[np.floating]], float],
    dim: int,
    budget: int = 64,
    seed: int = 0,
    x0: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.float64], float, list[float]]:
    try:
        import optuna
    except ImportError:
        from mixing_plugin_decoder.estimators.random_search import random_search

        return random_search(objective, dim=dim, budget=budget, seed=seed, x0=x0)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history: list[float] = []

    def _trial(trial: optuna.Trial) -> float:
        vec = np.asarray(
            [trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(dim)],
            dtype=np.float64,
        )
        loss = float(objective(vec))
        history.append(loss)
        return loss

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    if x0 is not None:
        start = np.clip(np.asarray(x0, dtype=np.float64).ravel(), 0.0, 1.0)
        if start.size != dim:
            raise ValueError(f"x0 size {start.size} != dim {dim}")
        study.enqueue_trial({f"x{i}": float(start[i]) for i in range(dim)})
    study.optimize(_trial, n_trials=budget)
    best = np.asarray(
        [study.best_params[f"x{i}"] for i in range(dim)], dtype=np.float64
    )
    return best, float(study.best_value), history
