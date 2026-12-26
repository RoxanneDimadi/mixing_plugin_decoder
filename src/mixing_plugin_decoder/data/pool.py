"""Pools of dry audio, split by source before any clip is cut or rendered.

A ``SourceGroup`` is the unit that must not straddle train and test: a song, a
drummer, a composition, an instrument. Everything cut from a group stays together.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from mixing_plugin_decoder.data.synthetic import make_music_clip

SYNTHETIC = "synthetic"


@dataclass(frozen=True)
class SourceGroup:
    family: str  # drums, piano, musdb, synthetic, ...
    group_id: str
    files: tuple[str, ...] = ()
    synthetic_seed: int = 0
    official_split: str | None = None  # honoured when the dataset defines one

    @property
    def key(self) -> str:
        return f"{self.family}/{self.group_id}"


def synthetic_groups(count: int, seed: int = 0) -> list[SourceGroup]:
    return [
        SourceGroup(SYNTHETIC, f"voice_{seed}_{i}", synthetic_seed=seed * 1_000_003 + i)
        for i in range(count)
    ]


def folder_groups(root: str | Path) -> list[SourceGroup]:
    """Read ``root/<family>/<group>/*.wav`` (see scripts/fetch_real_audio.py)."""
    found: dict[tuple[str, str], list[str]] = defaultdict(list)
    base = Path(root)
    for path in sorted(base.glob("*/*/*.wav")):
        found[(path.parts[-3], path.parts[-2])].append(str(path))
    return [SourceGroup(f, g, tuple(files)) for (f, g), files in sorted(found.items())]


def musdb_groups(data_root: str | Path) -> list[SourceGroup]:
    """One group per MUSDB song, using its isolated stems and its official split.

    Stems, not ``mixture``: finished mixes already carry compression and reverb, so
    they are not dry and blur what the rendered effect did.
    """
    from mixing_plugin_decoder.data.musdb import discover_musdb

    groups = []
    for track in discover_musdb(data_root):
        stems = [track.stem_path(s) for s in ("drums", "bass", "other", "vocals")]
        files = tuple(str(p) for p in stems if p.is_file())
        if files:
            groups.append(
                SourceGroup("musdb", track.song_id, files, official_split=track.split)
            )
    return groups


def discover_groups(
    audio_dir: str | Path | None, data_root: str | Path | None
) -> list[SourceGroup]:
    """Every real recording available locally (empty when there is none)."""
    groups: list[SourceGroup] = []
    if audio_dir and Path(audio_dir).is_dir():
        groups += folder_groups(audio_dir)
    if data_root:
        with contextlib.suppress(FileNotFoundError):
            groups += musdb_groups(data_root)
    return groups


def split_groups(
    groups: list[SourceGroup],
    *,
    val_size: float = 0.15,
    test_size: float = 0.2,
    family_test_size: dict[str, float] | None = None,
    holdout_families: tuple[str, ...] = (),
    seed: int = 0,
) -> dict[str, list[SourceGroup]]:
    """Split whole groups into train/val/test, balanced within each family.

    ``holdout_families`` go entirely to ``unseen``: material of a kind the model never
    trains on, which is the closest stand-in for a user's own recording.
    ``family_test_size`` overrides ``test_size`` for families with few groups.
    """
    out: dict[str, list[SourceGroup]] = {
        "train": [],
        "val": [],
        "test": [],
        "unseen": [],
    }
    by_family: dict[str, list[SourceGroup]] = defaultdict(list)
    for group in groups:
        if group.family in holdout_families:
            out["unseen"].append(group)
        elif group.official_split == "test":
            out["test"].append(group)
        else:
            by_family[group.family].append(group)
    rng = np.random.default_rng(seed)
    for family, members in sorted(by_family.items()):
        if len(members) < 3:
            raise ValueError(
                f"Family {family!r} has {len(members)} group(s); need 3 or more "
                "to keep train, val and test apart."
            )
        members = [members[i] for i in rng.permutation(len(members))]
        has_official_test = any(g.family == family for g in out["test"])
        share = (family_test_size or {}).get(family, test_size)
        n_test = 0 if has_official_test else max(1, round(len(members) * share))
        n_val = max(1, round(len(members) * val_size))
        out["test"] += members[:n_test]
        out["val"] += members[n_test : n_test + n_val]
        out["train"] += members[n_test + n_val :]
    assert_disjoint(out)
    return out


def assert_disjoint(splits: dict[str, list[SourceGroup]]) -> None:
    owner: dict[str, str] = {}
    for split, groups in splits.items():
        for group in groups:
            if owner.setdefault(group.key, split) != split:
                raise AssertionError(
                    f"{group.key} is in both {owner[group.key]} and {split}"
                )


def resample(x: NDArray[np.floating], src: int, dst: int) -> NDArray[np.float32]:
    if src == dst:
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly

    div = gcd(src, dst)
    y = resample_poly(np.asarray(x, dtype=np.float64), dst // div, src // div, axis=-1)
    return y.astype(np.float32)


def to_stereo(x: NDArray[np.floating]) -> NDArray[np.float32]:
    """(n,), (1, n) or (2+, n) -> (2, n).

    Mono input to a Freeverb-style reverb makes ``width`` and ``wet_level`` one and the
    same control, so every clip is rendered in stereo.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    return np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x[:2]


def load_excerpt(
    group: SourceGroup,
    rng: np.random.Generator,
    seconds: float,
    sample_rate: int,
    *,
    min_rms_db: float = -45.0,
    tries: int = 6,
) -> NDArray[np.float32] | None:
    """Random stereo excerpt from a group, or None if only near-silence was found."""
    for _ in range(tries):
        if group.family == SYNTHETIC:
            x = make_music_clip(
                group.synthetic_seed, int(rng.integers(1 << 31)), seconds, sample_rate
            )
        else:
            path = group.files[int(rng.integers(len(group.files)))]
            info = sf.info(path)
            want = int(seconds * info.samplerate)
            start = int(rng.integers(max(1, info.frames - want + 1)))
            raw, sr = sf.read(
                path, start=start, frames=want, always_2d=True, dtype="float32"
            )
            x = resample(to_stereo(raw.T), sr, sample_rate)
        n = int(seconds * sample_rate)
        x = x[:, :n]
        if x.shape[1] < n:
            x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
        if 20 * np.log10(float(np.sqrt(np.mean(x**2))) + 1e-12) > min_rms_db:
            return x
    return None
