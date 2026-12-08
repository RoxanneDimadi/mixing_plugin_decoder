"""Inference-time optimization over plugin parameters (ST-ITO style)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.base import EmbeddingBackend, pairwise_distance
from mixing_plugin_decoder.estimators.cmaes import cmaes_minimize
from mixing_plugin_decoder.estimators.optuna_tpe import optuna_minimize
from mixing_plugin_decoder.plugins.chain import PluginChain

OptimizerName = Literal["cmaes", "optuna", "random"]


@dataclass
class ITOConfig:
    optimizer: OptimizerName = "cmaes"
    budget: int = 64
    metric: str = "l2"
    seed: int = 0
    # Optional normalized warm-start in [0, 1]^dim (e.g. regressor prediction).
    x0: NDArray[np.floating] | None = None


@dataclass
class ITOResult:
    best_params: dict[str, float]
    best_vector: NDArray[np.float64]
    best_loss: float
    history: list[float]
    optimizer: str
    warm_started: bool = False


def _objective_factory(
    dry: NDArray[np.floating],
    target_emb: NDArray[np.floating],
    chain: PluginChain,
    embedder: EmbeddingBackend,
    sample_rate: int,
    metric: str,
):
    def objective(vector: NDArray[np.floating]) -> float:
        params = chain.denormalize(vector)
        rendered = chain.render(dry, sample_rate=sample_rate, params=params)
        emb = embedder.embed(rendered, sample_rate)
        return pairwise_distance(emb, target_emb, metric=metric)

    return objective


def run_ito(
    dry: NDArray[np.floating],
    target: NDArray[np.floating],
    chain: PluginChain,
    embedder: EmbeddingBackend,
    sample_rate: int,
    config: ITOConfig | None = None,
) -> ITOResult:
    """Gradient-free search minimizing embedding distance to the target."""
    cfg = config or ITOConfig()
    target_emb = embedder.embed(target, sample_rate)
    objective = _objective_factory(
        dry, target_emb, chain, embedder, sample_rate, cfg.metric
    )
    dim = chain.vector_size()
    x0 = cfg.x0

    if cfg.optimizer == "cmaes":
        best_vec, best_loss, history = cmaes_minimize(
            objective, dim=dim, budget=cfg.budget, seed=cfg.seed, x0=x0
        )
    elif cfg.optimizer == "optuna":
        best_vec, best_loss, history = optuna_minimize(
            objective, dim=dim, budget=cfg.budget, seed=cfg.seed, x0=x0
        )
    elif cfg.optimizer == "random":
        from mixing_plugin_decoder.estimators.random_search import random_search

        best_vec, best_loss, history = random_search(
            objective, dim=dim, budget=cfg.budget, seed=cfg.seed, x0=x0
        )
    else:
        raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")

    return ITOResult(
        best_params=chain.denormalize(best_vec),
        best_vector=np.asarray(best_vec, dtype=np.float64),
        best_loss=float(best_loss),
        history=history,
        optimizer=cfg.optimizer,
        warm_started=x0 is not None,
    )


def compare_true_vs_estimated(
    chain: PluginChain,
    true_params: dict[str, float],
    estimated_params: dict[str, float],
) -> list[dict[str, Any]]:
    """Side-by-side true vs estimated settings on the normalized 0–1 scale."""
    true_v = chain.normalize(true_params)
    est_v = chain.normalize(estimated_params)
    rows = []
    non_id = set(chain.non_identifiable_params())
    for name, t, e in zip(chain.param_names(), true_v, est_v, strict=True):
        rows.append(
            {
                "parameter": name,
                "true_norm": float(t),
                "estimated_norm": float(e),
                "abs_error": float(abs(t - e)),
                "non_identifiable": name in non_id,
            }
        )
    return rows
