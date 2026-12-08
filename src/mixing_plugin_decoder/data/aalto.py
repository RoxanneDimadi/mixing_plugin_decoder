"""Discover and load Aalto / Neural Tape dry→wet pairs (AKAI reel-to-reel)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

# Dry input lives under akai_input; wet tape capture under akai.
DEFAULT_DRY_VARIANT = "akai_input"
DEFAULT_WET_VARIANT = "akai"


@dataclass(frozen=True)
class AaltoPair:
    clip_id: str
    split: str
    dry_path: Path
    wet_path: Path
    song_id: str | None = None
    machine: str = "akai"
    condition: str | None = None

    def load_dry(
        self,
        *,
        mono: bool = True,
        target_sr: int | None = None,
    ) -> tuple[NDArray[np.float32], int]:
        return _load_wav(self.dry_path, mono=mono, target_sr=target_sr)

    def load_wet(
        self,
        *,
        mono: bool = True,
        target_sr: int | None = None,
    ) -> tuple[NDArray[np.float32], int]:
        return _load_wav(self.wet_path, mono=mono, target_sr=target_sr)


def discover_aalto_pairs(
    data_root: str | Path,
    *,
    dry_variant: str = DEFAULT_DRY_VARIANT,
    wet_variant: str = DEFAULT_WET_VARIANT,
    splits: tuple[str, ...] = ("train", "val", "test"),
    limit: int | None = None,
) -> list[AaltoPair]:
    """Pair dry/wet WAVs under processed/aalto/{dry,wet}/{split}/."""
    root = Path(data_root)
    processed = _find_aalto_processed(root)
    dry_root = processed / dry_variant
    wet_root = processed / wet_variant
    if not dry_root.is_dir() or not wet_root.is_dir():
        raise FileNotFoundError(
            f"Expected {dry_root} and {wet_root}. "
            "Point MPD_DATA_ROOT at the course data tree that contains processed/aalto."
        )

    pairs: list[AaltoPair] = []
    for split in splits:
        dry_split = dry_root / split
        wet_split = wet_root / split
        if not dry_split.is_dir():
            continue
        for dry_path in sorted(dry_split.glob("*.wav")):
            wet_name = _dry_to_wet_name(dry_path.name, dry_variant, wet_variant)
            wet_path = wet_split / wet_name
            if not wet_path.is_file():
                alt = wet_split / dry_path.name.replace(
                    f"{dry_variant}__", f"{wet_variant}__", 1
                )
                if alt.is_file():
                    wet_path = alt
                else:
                    continue
            condition = _parse_condition(dry_path.name)
            song_id = condition or dry_path.stem
            pairs.append(
                AaltoPair(
                    clip_id=dry_path.stem,
                    split=split,
                    dry_path=dry_path,
                    wet_path=wet_path,
                    song_id=song_id,
                    machine=wet_variant,
                    condition=condition,
                )
            )
            if limit is not None and len(pairs) >= limit:
                return pairs
    if not pairs:
        raise FileNotFoundError(f"No Aalto dry/wet pairs under {processed}")
    return pairs


def load_aalto_manifest(
    path: str | Path, data_root: str | Path | None = None
) -> list[AaltoPair]:
    """Load pairs from aalto_clips.parquet (course layout: source + pair_id + path)."""
    import pandas as pd

    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    root = Path(data_root) if data_root else path.parents[1]

    if "pair_id" in frame.columns and "source" in frame.columns and "path" in frame.columns:
        return _pairs_from_course_manifest(frame, root)

    # Generic dry_path / wet_path columns
    pairs: list[AaltoPair] = []
    for row in frame.to_dict(orient="records"):
        dry = Path(str(row.get("dry_path") or row.get("input_path") or ""))
        wet = Path(str(row.get("wet_path") or row.get("output_path") or ""))
        if not dry.is_absolute():
            dry = root / dry
        if not wet.is_absolute():
            wet = root / wet
        if not dry.is_file() or not wet.is_file():
            continue
        clip_id = str(row.get("clip_id") or dry.stem)
        split = str(row.get("split") or "train")
        song_id = str(row.get("song_id") or row.get("tape_config") or clip_id)
        pairs.append(
            AaltoPair(
                clip_id=clip_id,
                split=split,
                dry_path=dry,
                wet_path=wet,
                song_id=song_id,
                machine=str(row.get("machine") or DEFAULT_WET_VARIANT),
                condition=str(row["tape_config"]) if row.get("tape_config") else None,
            )
        )
    return pairs


def _pairs_from_course_manifest(frame, root: Path) -> list[AaltoPair]:
    dry_rows = frame[frame["source"] == DEFAULT_DRY_VARIANT]
    wet_by_pair = {
        str(r["pair_id"]): r
        for r in frame[frame["source"] == DEFAULT_WET_VARIANT].to_dict(orient="records")
    }
    # Also index wet by matching stem after variant swap for start_s alignment.
    wet_by_key: dict[tuple[str, float], dict] = {}
    for r in frame[frame["source"] == DEFAULT_WET_VARIANT].to_dict(orient="records"):
        wet_by_key[(str(r["pair_id"]), float(r.get("start_s", 0.0)))] = r

    pairs: list[AaltoPair] = []
    for row in dry_rows.to_dict(orient="records"):
        pair_id = str(row["pair_id"])
        start_s = float(row.get("start_s", 0.0))
        wet_row = wet_by_key.get((pair_id, start_s)) or wet_by_pair.get(pair_id)
        if wet_row is None:
            continue
        dry = root / Path(str(row["path"]))
        wet = root / Path(str(wet_row["path"]))
        if not dry.is_file() or not wet.is_file():
            continue
        condition = str(row.get("tape_config") or "")
        pairs.append(
            AaltoPair(
                clip_id=str(row.get("clip_id") or dry.stem),
                split=str(row.get("split") or "train"),
                dry_path=dry,
                wet_path=wet,
                song_id=condition or pair_id,
                machine=DEFAULT_WET_VARIANT,
                condition=condition or None,
            )
        )
    return pairs


def _find_aalto_processed(root: Path) -> Path:
    candidates = [
        root / "processed" / "aalto",
        root / "aalto",
        root,
    ]
    for cand in candidates:
        if (cand / DEFAULT_DRY_VARIANT).is_dir() and (cand / DEFAULT_WET_VARIANT).is_dir():
            return cand
    raise FileNotFoundError(
        f"No processed/aalto/{{{DEFAULT_DRY_VARIANT},{DEFAULT_WET_VARIANT}}} under {root}"
    )


def _dry_to_wet_name(dry_name: str, dry_variant: str, wet_variant: str) -> str:
    if dry_name.startswith(f"{dry_variant}__"):
        return wet_variant + "__" + dry_name[len(dry_variant) + 2 :]
    if dry_name.startswith(f"{dry_variant}_"):
        return wet_variant + "_" + dry_name[len(dry_variant) + 1 :]
    return dry_name


def _parse_condition(filename: str) -> str | None:
    # e.g. akai_input__3.75IPS_SCOTCH__train__0__000000000.wav
    parts = Path(filename).stem.split("__")
    if len(parts) >= 2:
        return parts[1]
    return None


def _load_wav(
    path: Path,
    *,
    mono: bool = True,
    target_sr: int | None = None,
) -> tuple[NDArray[np.float32], int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    x = audio.T
    if mono:
        x = np.mean(x, axis=0, keepdims=True)
    if target_sr is not None and int(sr) != target_sr:
        from mixing_plugin_decoder.data.musdb import _resample

        x = _resample(x, int(sr), target_sr)
        sr = target_sr
    return x.astype(np.float32, copy=False), int(sr)
