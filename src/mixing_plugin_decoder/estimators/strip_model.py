"""Network that says which effects of a strip are on, and where their knobs are."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.data.strip import Strip, StripSet
from mixing_plugin_decoder.embeddings.strip_features import STRIP_FEATURE_VERSION
from mixing_plugin_decoder.estimators.warmstart import chain_ranges


class StripModel:
    """Shared trunk with one on/off output per effect and one per setting."""

    def __init__(
        self,
        n_in: int,
        n_effects: int,
        owner: NDArray[np.integer],
        *,
        hidden: int = 1024,
        dropout: float = 0.2,
        seed: int = 0,
    ) -> None:
        import torch
        from torch import nn

        torch.manual_seed(seed)
        self.sizes = {"n_in": n_in, "n_effects": n_effects, "hidden": hidden}
        self.dropout, self.seed = dropout, seed
        self.owner = np.asarray(owner, dtype=np.int64)
        self.meta: dict[str, Any] = {}
        self.history: list[dict[str, float]] = []

        def block(a: int, b: int) -> list[nn.Module]:
            return [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Dropout(dropout)]

        self.net = nn.Sequential(
            *block(n_in, hidden),
            *block(hidden, hidden),
            *block(hidden, hidden // 2),
            nn.Linear(hidden // 2, n_effects + self.owner.size),
        )
        self.mean = np.zeros(n_in, np.float32)
        self.std = np.ones(n_in, np.float32)

    def _scaled(self, x: NDArray[np.floating]):
        import torch

        z = (np.asarray(x, np.float32) - self.mean) / self.std
        return torch.from_numpy(np.clip(z, -6, 6))

    def fit(
        self,
        train: StripSet,
        val: StripSet,
        *,
        lr: float = 1e-3,
        epochs: int = 80,
        batch_size: int = 256,
        weight_decay: float = 0.02,
        patience: int = 15,
    ) -> StripModel:
        """Train, and keep the epoch that did best on the validation sources."""
        import torch
        from torch.nn import functional

        self.mean = train.x.mean(axis=0)
        self.std = np.maximum(train.x.std(axis=0), 1e-3)
        n_on = self.sizes["n_effects"]
        owner = torch.from_numpy(self.owner)

        def loss_of(x, on, y):  # type: ignore[no-untyped-def]
            raw = self.net(x)
            detect = functional.binary_cross_entropy_with_logits(raw[:, :n_on], on)
            # A setting of an effect that is off has no right answer.
            mask = on[:, owner]
            error = (torch.sigmoid(raw[:, n_on:]) - y).abs() * mask
            return detect, error.sum() / mask.sum().clamp(min=1)

        def tensors(s: StripSet):  # type: ignore[no-untyped-def]
            return self._scaled(s.x), torch.from_numpy(s.on), torch.from_numpy(s.y)

        xt, ont, yt = tensors(train)
        held_out = tensors(val)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        shuffle = torch.Generator().manual_seed(self.seed)
        best, best_state, stale = float("inf"), None, 0
        for _ in range(epochs):
            self.net.train()
            running = 0.0
            for batch in torch.randperm(len(xt), generator=shuffle).split(batch_size):
                opt.zero_grad()
                detect, setting = loss_of(xt[batch], ont[batch], yt[batch])
                loss = detect + setting
                loss.backward()
                opt.step()
                running += float(loss.detach()) * len(batch)
            schedule.step()
            self.net.eval()
            with torch.no_grad():
                detect, setting = (float(v) for v in loss_of(*held_out))
            self.history.append(
                {"train": running / len(xt), "val_detect": detect, "val_setting": setting}
            )
            if detect + setting < best - 1e-5:
                best, stale = detect + setting, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        assert best_state is not None
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict(
        self, x: NDArray[np.floating]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """(probability each effect is on, search-space settings) per row."""
        import torch

        self.net.eval()
        with torch.no_grad():
            out = torch.sigmoid(self.net(self._scaled(x))).numpy()
        n = self.sizes["n_effects"]
        return out[:, :n], out[:, n:]

    def save(self, path: str | Path, meta: dict[str, Any]) -> Path:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "mean": torch.from_numpy(self.mean),
                "std": torch.from_numpy(self.std),
                "sizes": self.sizes,
                "owner": self.owner.tolist(),
                "meta": meta,
            },
            path,
        )
        path.with_suffix(path.suffix + ".meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: str | Path, strip: Strip) -> StripModel:
        """Load a detector, refusing one trained on other features, effects or ranges."""
        import torch

        saved = torch.load(path, map_location="cpu", weights_only=True)
        meta = saved["meta"]
        if (
            meta.get("features") != STRIP_FEATURE_VERSION
            or meta.get("param_ranges") != chain_ranges(strip.chain)
        ):
            raise ValueError(
                f"{path} does not match configs/strip.yaml. Retrain it: "
                "uv run python scripts/train_detector.py"
            )
        sizes = saved["sizes"]
        model = cls(
            sizes["n_in"], sizes["n_effects"], saved["owner"], hidden=sizes["hidden"]
        )
        model.net.load_state_dict(saved["state_dict"])
        model.mean, model.std = saved["mean"].numpy(), saved["std"].numpy()
        model.net.eval()
        model.meta = meta
        return model
