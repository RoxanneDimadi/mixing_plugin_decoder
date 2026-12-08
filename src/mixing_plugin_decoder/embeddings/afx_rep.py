"""AFx-Rep encoder (ST-ITO Cnn14); mel-stats fallback when checkpoint is missing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.mel_stats import MelStatsEmbedding

# Matches Hugging Face csteinmetz1/afx-rep config.yaml encoder.init_args
_AFX_DEFAULTS = {
    "embed_dim": 512,
    "sample_rate": 48000.0,
    "window_size": 2048,
    "hop_size": 1024,
    "mel_bins": 128,
    "fmin": 20.0,
    "fmax": 20000.0,
    "use_batchnorm": True,
    "input_norm": "minmax",
}
_AFX_TARGET_SR = 48000
_AFX_MAX_SAMPLES = 262144  # ~5.46 s at 48 kHz (ST-ITO training length)


class AFxRepEmbedding:
    """Effects-aware encoder from ST-ITO / AFx-Rep.

    Loads the Lightning ``afx-rep.ckpt`` encoder weights into the vendored Cnn14
    (``afx_cnn14``). Falls back to FX-sensitive mel stats when the checkpoint or
    torch/torchlibrosa stack is unavailable.
    """

    name = "afx_rep"

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        embed_mode: str = "concat",
        device: str | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.embed_mode = embed_mode
        self.device = device or "cpu"
        self._fallback = MelStatsEmbedding(include_fx_cues=True)
        self._using_fallback = True
        self._torch_model = None
        self.embed_dim: int = int(self._fallback.embed(np.zeros(1024, dtype=np.float32), 44100).shape[0])
        if self.checkpoint and self.checkpoint.exists():
            self._try_load(self.checkpoint)

    @property
    def using_fallback(self) -> bool:
        return self._using_fallback

    def _try_load(self, path: Path) -> None:
        try:
            import torch

            from mixing_plugin_decoder.embeddings.afx_cnn14 import Cnn14

            cfg = dict(_AFX_DEFAULTS)
            cfg_path = path.with_name("config.yaml")
            if not cfg_path.exists():
                # download_assets writes afx_rep.pt; config may sit beside it.
                alt = path.parent / "afx-rep-config.yaml"
                cfg_path = alt if alt.exists() else cfg_path
            if cfg_path.exists():
                import yaml

                raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                enc = (
                    raw.get("model", {})
                    .get("init_args", {})
                    .get("encoder", {})
                    .get("init_args", {})
                )
                if isinstance(enc, dict) and enc:
                    cfg.update(enc)

            model = Cnn14(**cfg)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            state_dict = _extract_encoder_state(checkpoint)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            model.to(self.device)
            self._torch_model = model
            self._using_fallback = False
            dim = int(cfg["embed_dim"])
            self.embed_dim = dim * 2 if self.embed_mode == "concat" else dim
        except Exception:
            self._using_fallback = True
            self._torch_model = None

    def embed(
        self, audio: NDArray[np.floating], sample_rate: int
    ) -> NDArray[np.float32]:
        if self._torch_model is not None:
            try:
                return self._embed_torch(audio, sample_rate)
            except Exception:
                pass
        return self._fallback.embed(audio, sample_rate)

    def _embed_torch(
        self, audio: NDArray[np.floating], sample_rate: int
    ) -> NDArray[np.float32]:
        import torch
        import torch.nn.functional as F
        import torchaudio

        x = np.asarray(audio, dtype=np.float32)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        elif x.ndim == 2 and x.shape[0] > x.shape[1] and x.shape[1] <= 8:
            # likely (samples, channels)
            x = x.T
        # Ensure stereo for mid/side pathway (duplicate mono).
        if x.shape[0] == 1:
            x = np.concatenate([x, x], axis=0)
        elif x.shape[0] > 2:
            x = x[:2]

        tensor = torch.from_numpy(x).unsqueeze(0)  # (1, ch, samples)
        if sample_rate != _AFX_TARGET_SR:
            tensor = torchaudio.functional.resample(tensor, sample_rate, _AFX_TARGET_SR)

        # Peak-normalize per ST-ITO get_param_embeds.
        peak = tensor.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-8)
        tensor = tensor / peak

        seq_len = tensor.shape[-1]
        if seq_len > _AFX_MAX_SAMPLES:
            tensor = tensor[..., :_AFX_MAX_SAMPLES]
        elif seq_len < _AFX_MAX_SAMPLES:
            tensor = F.pad(tensor, (0, _AFX_MAX_SAMPLES - seq_len), mode="replicate")

        tensor = tensor.to(self.device)
        with torch.no_grad():
            mid, side = self._torch_model(tensor)
            mid = F.normalize(mid, p=2, dim=-1)
            side = F.normalize(side, p=2, dim=-1)
            if self.embed_mode == "concat":
                out = torch.cat([mid, side], dim=-1)
            elif self.embed_mode == "mid":
                out = mid
            elif self.embed_mode == "mean":
                out = 0.5 * (mid + side)
            else:
                out = torch.cat([mid, side], dim=-1)
        return out.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)


def _extract_encoder_state(checkpoint: object) -> dict:
    """Pull Cnn14 weights from a Lightning ckpt or a plain state_dict."""
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        raw = checkpoint["state_dict"]
        out = {}
        for k, v in raw.items():
            if k.startswith("encoder."):
                out[k.replace("encoder.", "", 1)] = v
        if out:
            return out
        # Already encoder-only keys
        return {k: v for k, v in raw.items() if not k.startswith("model.")}
    if isinstance(checkpoint, dict) and all(
        isinstance(k, str) for k in checkpoint.keys()
    ):
        # Plain state_dict; strip optional encoder. prefix.
        if any(k.startswith("encoder.") for k in checkpoint):
            return {
                k.replace("encoder.", "", 1): v
                for k, v in checkpoint.items()
                if k.startswith("encoder.")
            }
        return checkpoint  # type: ignore[return-value]
    raise TypeError(f"Unrecognized checkpoint payload type: {type(checkpoint)}")
