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
) -> tuple[NDArray[np.float64], float, list[float]]:
    try:
        import optuna
    except ImportError:
        from mixing_plugin_decoder.estimators.random_search import random_search

        return random_search(objective, dim=dim, budget=budget, seed=seed)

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
    study.optimize(_trial, n_trials=budget)
    best = np.asarray(
        [study.best_params[f"x{i}"] for i in range(dim)], dtype=np.float64
    )
    return best, float(study.best_value), history
