"""Audio embeddings: AFx-Rep (primary), CLAP and mel-stats (baselines)."""

from mixing_plugin_decoder.embeddings.base import (
    EmbeddingBackend,
    get_embedding_backend,
)

__all__ = ["EmbeddingBackend", "get_embedding_backend"]
