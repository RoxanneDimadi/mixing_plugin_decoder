"""Embedding backend protocol and factory with optional heavy deps."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class EmbeddingBackend(Protocol):
    name: str

    def embed(
        self, audio: NDArray[np.floating], sample_rate: int
    ) -> NDArray[np.float32]:
        """Return a 1-D embedding vector."""


def pairwise_distance(
    a: NDArray[np.floating],
    b: NDArray[np.floating],
    metric: str = "l2",
) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch {x.shape} vs {y.shape}")
    if metric == "l2":
        return float(np.linalg.norm(x - y))
    if metric == "cosine":
        denom = float(np.linalg.norm(x) * np.linalg.norm(y)) + 1e-12
        return float(1.0 - np.dot(x, y) / denom)
    raise ValueError(f"Unknown metric {metric!r}")


def get_embedding_backend(name: str = "mel_stats", **kwargs: object) -> EmbeddingBackend:
    key = name.lower().strip()
    if key in {"mel", "mel_stats", "mel-stats"}:
        from mixing_plugin_decoder.embeddings.mel_stats import MelStatsEmbedding

        return MelStatsEmbedding(**kwargs)  # type: ignore[arg-type]
    if key in {"clap"}:
        from mixing_plugin_decoder.embeddings.clap import CLAPEmbedding

        return CLAPEmbedding(**kwargs)  # type: ignore[arg-type]
    if key in {"afx", "afx_rep", "afx-rep"}:
        from mixing_plugin_decoder.embeddings.afx_rep import AFxRepEmbedding

        return AFxRepEmbedding(**kwargs)  # type: ignore[arg-type]
    raise ValueError(f"Unknown embedding backend {name!r}")
