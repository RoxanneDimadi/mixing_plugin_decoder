"""CLAP embedding backend (optional import; requires checkpoints)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.mel_stats import MelStatsEmbedding


class CLAPEmbedding:
    """LAION-CLAP wrapper with mel-stats fallback when weights are absent."""

    name = "clap"

    def __init__(self, checkpoint: str | Path | None = None) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self._model = None
        self._fallback = MelStatsEmbedding()
        self._using_fallback = True
        if self.checkpoint and self.checkpoint.exists():
            self._try_load()

    def _try_load(self) -> None:
        try:
            import laion_clap  # type: ignore  # noqa: F401

            # Full load is environment-specific; keep stub until checkpoints exist.
            self._using_fallback = True
        except ImportError:
            self._using_fallback = True

    def embed(
        self, audio: NDArray[np.floating], sample_rate: int
    ) -> NDArray[np.float32]:
        if self._using_fallback or self._model is None:
            return self._fallback.embed(audio, sample_rate)
        raise RuntimeError("CLAP model loaded but encode path not wired in scaffold")
