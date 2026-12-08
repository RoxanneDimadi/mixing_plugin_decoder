"""AFx-Rep encoder stub (ST-ITO primary); falls back without weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.mel_stats import MelStatsEmbedding


class AFxRepEmbedding:
    """Effects-aware encoder from ST-ITO; optional until checkpoints are installed."""

    name = "afx_rep"

    def __init__(self, checkpoint: str | Path | None = None) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self._fallback = MelStatsEmbedding()
        self._using_fallback = True
        if self.checkpoint and self.checkpoint.exists():
            # Weights are not committed; loading is documented in docs/SETUP.md.
            self._using_fallback = True

    def embed(
        self, audio: NDArray[np.floating], sample_rate: int
    ) -> NDArray[np.float32]:
        # TODO: replace with real AFx-Rep forward pass when checkpoint is present.
        return self._fallback.embed(audio, sample_rate)
