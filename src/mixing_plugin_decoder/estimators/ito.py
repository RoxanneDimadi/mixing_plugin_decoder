"""Inference-time optimization over plugin parameters (ST-ITO style)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.base import EmbeddingBackend, pairwise_distance
from mixing_plugin_decoder.estimators.cmaes import cmaes_minimize
from mixing_plugin_decoder.estimators.objective import SpectralMatch
from mixing_plugin_decoder.estimators.optuna_tpe import optuna_minimize
from mixing_plugin_decoder.plugins.chain import PluginChain

OptimizerName = Literal["cmaes", "optuna", "random"]
ObjectiveName = Literal["spectral", "embedding"]


@dataclass
class ITOConfig:
    optimizer: OptimizerName = "cmaes"
    budget: int = 64
    metric: str = "l2"
    seed: int = 0
    # Optional warm start on the linear 0-1 scale of ``PluginChain.normalize``.
    x0: NDArray[np.floating] | None = None
    # "spectral" when the target is the dry clip processed (aligned in time),
    # "embedding" when it is other material whose style should be matched.
    objective: ObjectiveName = "spectral"
    warmup: int = 0  # leading samples to render but not compare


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
    target: NDArray[np.floating],
    chain: PluginChain,
    embedder: EmbeddingBackend,
    sample_rate: int,
    cfg: ITOConfig,
):
    if cfg.objective == "spectral":
        distance = SpectralMatch(target, warmup=cfg.warmup).distance
    elif cfg.objective == "embedding":
        target_emb = embedder.embed(target[..., cfg.warmup :], sample_rate)

        def distance(audio: NDArray[np.floating]) -> float:
            emb = embedder.embed(audio[..., cfg.warmup :], sample_rate)
            return pairwise_distance(emb, target_emb, metric=cfg.metric)

    else:
        raise ValueError(f"Unknown objective {cfg.objective!r}")

    def objective(vector: NDArray[np.floating]) -> float:
        params = chain.from_search(vector)
        return distance(chain.render(dry, sample_rate=sample_rate, params=params))

    return objective


def run_ito(
    dry: NDArray[np.floating],
    target: NDArray[np.floating],
    chain: PluginChain,
    embedder: EmbeddingBackend,
    sample_rate: int,
    config: ITOConfig | None = None,
) -> ITOResult:
    """Gradient-free search for the settings whose re-render best matches the target."""
    cfg = config or ITOConfig()
    if cfg.objective == "spectral":
        n = min(dry.shape[-1], target.shape[-1])
        dry, target = dry[..., :n], target[..., :n]
    objective = _objective_factory(dry, target, chain, embedder, sample_rate, cfg)
    dim = len(chain.free_param_names())
    x0 = None if cfg.x0 is None else chain.to_search(chain.denormalize(cfg.x0))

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

    best_params = chain.from_search(best_vec)
    return ITOResult(
        best_params=best_params,
        best_vector=chain.normalize(best_params),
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
    """Side-by-side true vs estimated settings on the linear normalized 0–1 scale."""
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


def search_errors(
    chain: PluginChain,
    true_params: dict[str, float],
    estimated_params: dict[str, float],
) -> dict[str, float]:
    """Absolute error per free parameter, on the scale used for training and scoring."""
    error = np.abs(chain.to_search(true_params) - chain.to_search(estimated_params))
    return dict(zip(chain.free_param_names(), map(float, error), strict=True))
