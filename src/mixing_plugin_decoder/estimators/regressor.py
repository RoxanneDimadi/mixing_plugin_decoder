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
    batch_size: int = 128
    dropout: float = 0.1
    weight_decay: float = 1e-2
    patience: int = 15  # epochs without validation improvement before stopping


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
        self.history: list[dict[str, float]] = []
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import torch
            from torch import nn

            torch.manual_seed(self.config.seed)

            dropout = self.config.dropout

            class MLP(nn.Module):
                def __init__(self, n_in: int, n_hidden: int, n_out: int) -> None:
                    super().__init__()
                    # Input scaling is learned from training data and saved with the
                    # weights, so inference cannot apply a different one.
                    self.register_buffer("mean", torch.zeros(n_in))
                    self.register_buffer("std", torch.ones(n_in))
                    self.net = nn.Sequential(
                        nn.Linear(n_in, n_hidden),
                        nn.LayerNorm(n_hidden),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(n_hidden, n_hidden),
                        nn.LayerNorm(n_hidden),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(n_hidden, n_out),
                        nn.Sigmoid(),
                    )

                def forward(self, x):  # type: ignore[no-untyped-def]
                    return self.net(((x - self.mean) / self.std).clamp(-6, 6))

            self._torch_model = MLP(self.n_in, self.config.hidden, self.n_out)
            self._backend = "torch"
        except ImportError:
            from sklearn.linear_model import Ridge

            self._sklearn_model = Ridge(alpha=1.0, random_state=self.config.seed)
            self._backend = "sklearn"

    def fit(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        x_val: NDArray[np.floating] | None = None,
        y_val: NDArray[np.floating] | None = None,
    ) -> ParameterRegressor:
        """Fit; with validation data, keep the epoch that did best on it."""
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if self._backend == "torch":
            import torch
            from torch import nn

            net = self._torch_model
            assert net is not None
            cfg = self.config
            net.mean.copy_(torch.from_numpy(x.mean(axis=0)))
            net.std.copy_(torch.from_numpy(np.maximum(x.std(axis=0), 1e-3)))
            opt = torch.optim.AdamW(
                net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
            )
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
            loss_fn = nn.L1Loss()  # the metric we report
            xt, yt = torch.from_numpy(x), torch.from_numpy(y)
            shuffle = torch.Generator().manual_seed(cfg.seed)
            best, best_state, stale = float("inf"), None, 0
            self.history = []
            for _ in range(cfg.epochs):
                net.train()
                running = 0.0
                for batch in torch.randperm(len(xt), generator=shuffle).split(
                    cfg.batch_size
                ):
                    opt.zero_grad()
                    loss = loss_fn(net(xt[batch]), yt[batch])
                    loss.backward()
                    opt.step()
                    running += float(loss.detach()) * len(batch)
                schedule.step()
                entry = {"train_mae": running / len(xt)}
                if x_val is not None and y_val is not None:
                    entry["val_mae"] = float(np.mean(np.abs(self.predict(x_val) - y_val)))
                self.history.append(entry)
                if "val_mae" not in entry:
                    continue
                if entry["val_mae"] < best - 1e-5:
                    best, stale = entry["val_mae"], 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    stale += 1
                    if stale >= cfg.patience:
                        break
            if best_state is not None:
                net.load_state_dict(best_state)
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
            try:
                model._torch_model.load_state_dict(payload["state_dict"])
            except RuntimeError as exc:
                raise ValueError(
                    f"{path} was written by an older version of this project. Retrain "
                    "it: uv run python scripts/download_assets.py --ensure-regressor "
                    "--force"
                ) from exc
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
