"""Discover and load MUSDB18-HQ stems / mixtures for rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

STEM_NAMES = ("mixture", "drums", "bass", "other", "vocals")


@dataclass(frozen=True)
class MusdbTrack:
    song_id: str
    split: str  # train | test
    root: Path

    def stem_path(self, stem: str = "mixture") -> Path:
        if stem not in STEM_NAMES:
            raise ValueError(f"Unknown stem {stem!r}; expected one of {STEM_NAMES}")
        return self.root / f"{stem}.wav"

    def load(
        self,
        stem: str = "mixture",
        *,
        start_sec: float = 0.0,
        duration_sec: float | None = None,
        mono: bool = True,
        target_sr: int | None = None,
    ) -> tuple[NDArray[np.float32], int]:
        path = self.stem_path(stem)
        if not path.is_file():
            raise FileNotFoundError(path)
        info = sf.info(str(path))
        sr = int(info.samplerate)
        start = max(0, int(start_sec * sr))
        frames = -1 if duration_sec is None else max(1, int(duration_sec * sr))
        audio, _ = sf.read(str(path), start=start, frames=frames, always_2d=True, dtype="float32")
        # soundfile returns (samples, channels)
        x = audio.T  # (channels, samples)
        if mono:
            x = np.mean(x, axis=0, keepdims=True)
        if target_sr is not None and target_sr != sr:
            x = _resample(x, sr, target_sr)
            sr = target_sr
        return x.astype(np.float32, copy=False), sr


def discover_musdb(
    data_root: str | Path,
    *,
    splits: tuple[str, ...] = ("train", "test"),
) -> list[MusdbTrack]:
    """Find MUSDB18-HQ tracks under common layouts."""
    root = Path(data_root)
    candidates = [
        root / "raw" / "musdb18hq",
        root / "musdb18hq",
        root,
    ]
    base: Path | None = None
    for cand in candidates:
        if (cand / "train").is_dir() or (cand / "test").is_dir():
            base = cand
            break
    if base is None:
        raise FileNotFoundError(
            f"No musdb18hq train/test folders under {data_root}. "
            "Expected .../musdb18hq/{train,test}/<song>/mixture.wav"
        )

    tracks: list[MusdbTrack] = []
    for split in splits:
        split_dir = base / split
        if not split_dir.is_dir():
            continue
        for song_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            mixture = song_dir / "mixture.wav"
            if mixture.is_file():
                tracks.append(
                    MusdbTrack(song_id=song_dir.name, split=split, root=song_dir)
                )
    if not tracks:
        raise FileNotFoundError(f"No MUSDB songs with mixture.wav under {base}")
    return tracks


def load_musdb_excerpt_manifest(path: str | Path) -> list[dict]:
    """Optional parquet/CSV of excerpt windows (from the course dataset)."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd

        frame = pd.read_parquet(path)
        return frame.to_dict(orient="records")
    if path.suffix == ".csv":
        import pandas as pd

        return pd.read_csv(path).to_dict(orient="records")
    raise ValueError(f"Unsupported manifest type: {path}")


def _resample(x: NDArray[np.floating], src_sr: int, dst_sr: int) -> NDArray[np.float32]:
    try:
        import torch
        import torchaudio

        tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
        y = torchaudio.functional.resample(tensor, src_sr, dst_sr)
        return y.numpy().astype(np.float32, copy=False)
    except Exception:
        # Linear fallback keeps imports light if torchaudio fails.
        n_src = x.shape[-1]
        n_dst = max(1, int(round(n_src * dst_sr / src_sr)))
        t_src = np.linspace(0.0, 1.0, n_src, endpoint=False)
        t_dst = np.linspace(0.0, 1.0, n_dst, endpoint=False)
        if x.ndim == 1:
            return np.interp(t_dst, t_src, x).astype(np.float32)
        return np.stack(
            [np.interp(t_dst, t_src, x[c]) for c in range(x.shape[0])], axis=0
        ).astype(np.float32)
