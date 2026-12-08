"""Direct regressor from (dry, target) embeddings to normalized parameters."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class RegressorConfig:
    hidden: int = 128
    lr: float = 1e-3
    epochs: int = 20
    seed: int = 0


class ParameterRegressor:
    """Small MLP; uses torch when available, else sklearn ridge fallback."""

    def __init__(self, n_in: int, n_out: int, config: RegressorConfig | None = None):
        self.n_in = n_in
        self.n_out = n_out
        self.config = config or RegressorConfig()
        self._torch_model = None
        self._sklearn_model = None
        self._backend = "none"
        self.meta: dict[str, Any] = {}
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import torch
            from torch import nn

            torch.manual_seed(self.config.seed)

            class MLP(nn.Module):
                def __init__(self, n_in: int, n_hidden: int, n_out: int) -> None:
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(n_in, n_hidden),
                        nn.ReLU(),
                        nn.Linear(n_hidden, n_hidden),
                        nn.ReLU(),
                        nn.Linear(n_hidden, n_out),
                        nn.Sigmoid(),
                    )

                def forward(self, x):  # type: ignore[no-untyped-def]
                    return self.net(x)

            self._torch_model = MLP(self.n_in, self.config.hidden, self.n_out)
            self._backend = "torch"
        except ImportError:
            from sklearn.linear_model import Ridge

            self._sklearn_model = Ridge(alpha=1.0, random_state=self.config.seed)
            self._backend = "sklearn"

    def fit(
        self, x: NDArray[np.floating], y: NDArray[np.floating]
    ) -> ParameterRegressor:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if self._backend == "torch":
            import torch
            from torch import nn

            assert self._torch_model is not None
            opt = torch.optim.Adam(self._torch_model.parameters(), lr=self.config.lr)
            loss_fn = nn.MSELoss()
            xt = torch.from_numpy(x)
            yt = torch.from_numpy(y)
            self._torch_model.train()
            for _ in range(self.config.epochs):
                opt.zero_grad()
                pred = self._torch_model(xt)
                loss = loss_fn(pred, yt)
                loss.backward()
                opt.step()
        else:
            assert self._sklearn_model is not None
            self._sklearn_model.fit(x, y)
        return self

    def predict(self, x: NDArray[np.floating]) -> NDArray[np.float32]:
        x = np.asarray(x, dtype=np.float32)
        if self._backend == "torch":
            import torch

            assert self._torch_model is not None
            self._torch_model.eval()
            with torch.no_grad():
                pred = self._torch_model(torch.from_numpy(x)).cpu().numpy()
            return np.asarray(pred, dtype=np.float32)
        assert self._sklearn_model is not None
        return np.asarray(self._sklearn_model.predict(x), dtype=np.float32)

    def save(self, path: str | Path, meta: dict[str, Any] | None = None) -> Path:
        """Persist weights + metadata for the plugin/download path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload_meta = {
            "n_in": self.n_in,
            "n_out": self.n_out,
            "backend": self._backend,
            "config": asdict(self.config),
            **(self.meta or {}),
            **(meta or {}),
        }
        if self._backend == "torch":
            import torch

            assert self._torch_model is not None
            torch.save(
                {
                    "state_dict": self._torch_model.state_dict(),
                    "meta": payload_meta,
                },
                path,
            )
        else:
            import joblib

            assert self._sklearn_model is not None
            joblib.dump({"model": self._sklearn_model, "meta": payload_meta}, path)
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        meta_path.write_text(json.dumps(payload_meta, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ParameterRegressor:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        # Torch checkpoints end in .pt / .pth; sklearn may use .joblib.
        if path.suffix in {".pt", ".pth", ".ckpt"}:
            import torch

            payload = torch.load(path, map_location="cpu", weights_only=False)
            meta = payload.get("meta") or {}
            cfg = RegressorConfig(**(meta.get("config") or {}))
            model = cls(int(meta["n_in"]), int(meta["n_out"]), cfg)
            assert model._torch_model is not None
            model._torch_model.load_state_dict(payload["state_dict"])
            model._torch_model.eval()
            model.meta = meta
            return model

        import joblib

        payload = joblib.load(path)
        meta = payload.get("meta") or {}
        cfg = RegressorConfig(**(meta.get("config") or {}))
        model = cls(int(meta["n_in"]), int(meta["n_out"]), cfg)
        model._sklearn_model = payload["model"]
        model._backend = "sklearn"
        model.meta = meta
        return model


def pair_feature(
    dry_emb: NDArray[np.floating], target_emb: NDArray[np.floating]
) -> NDArray[np.float32]:
    d = np.asarray(dry_emb, dtype=np.float32).ravel()
    t = np.asarray(target_emb, dtype=np.float32).ravel()
    return np.concatenate([d, t, d - t, d * t]).astype(np.float32)
