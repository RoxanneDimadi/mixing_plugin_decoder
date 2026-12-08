"""AFx-Rep encoder wrapper (ST-ITO primary); falls back without a loadable model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.mel_stats import MelStatsEmbedding


class AFxRepEmbedding:
    """Effects-aware encoder from ST-ITO; optional until checkpoints are installed.

    The Hugging Face ``afx-rep.ckpt`` is a Lightning checkpoint for the upstream
    ST-ITO architecture. Until that architecture package is vendored here, we:

    1. Prefer the checkpoint path when present (documented for downloads).
    2. Fall back to an FX-sensitive mel-stat embedding so the plugin/bridge keep
       working offline after ``download_assets.py --smoke``.
    """

    name = "afx_rep"

    def __init__(self, checkpoint: str | Path | None = None) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else None
        # Mel-stats with extra FX cues is the practical offline stand-in.
        self._fallback = MelStatsEmbedding(include_fx_cues=True)
        self._using_fallback = True
        self._torch_model = None
        if self.checkpoint and self.checkpoint.exists():
            self._try_load(self.checkpoint)

    def _try_load(self, path: Path) -> None:
        """Best-effort load. Upstream Lightning modules are not reimplemented here."""
        try:
            import torch

            payload = torch.load(path, map_location="cpu", weights_only=False)
            # If a plain state_dict / torchscript embedder ever ships under this
            # filename, prefer it; otherwise keep mel fallback (still "checkpoint present").
            if hasattr(payload, "eval") and callable(payload.eval):
                self._torch_model = payload.eval()
                self._using_fallback = False
                return
            if isinstance(payload, dict) and "embedder" in payload:
                model = payload["embedder"]
                if hasattr(model, "eval"):
                    self._torch_model = model.eval()
                    self._using_fallback = False
                    return
            # Checkpoint on disk is acknowledged but architecture is unavailable.
            self._using_fallback = True
        except Exception:
            self._using_fallback = True

    def embed(
        self, audio: NDArray[np.floating], sample_rate: int
    ) -> NDArray[np.float32]:
        if self._torch_model is not None:
            try:
                import torch

                x = np.asarray(audio, dtype=np.float32)
                if x.ndim > 1:
                    x = np.mean(x, axis=0)
                with torch.no_grad():
                    tensor = torch.from_numpy(x).unsqueeze(0)
                    out = self._torch_model(tensor, sample_rate)
                return np.asarray(out, dtype=np.float32).ravel()
            except Exception:
                pass
        return self._fallback.embed(audio, sample_rate)
