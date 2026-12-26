#!/usr/bin/env python3
"""Fetch a small real-instrument audio pool for training and evaluation.

Reads only the parts it needs from three public datasets (about 1 GB of traffic,
instead of the ~114 GB the full archives take), downloads two more in full (2.7 GB, for
guitar and vocals), and writes 16-bit WAVs laid out as

    <out>/<family>/<group>/<clip>.wav

``group`` is the unit the train/val/test split keeps together: the drummer, the
composition, the instrument, the guitarist or the singer. Licenses: Groove, NSynth,
GuitarSet and VocalSet are CC BY 4.0, MAESTRO is CC BY-NC-SA 4.0 (non-commercial).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf

BUCKET = "https://storage.googleapis.com"
GROOVE = f"{BUCKET}/magentadata/datasets/groove/groove-v1.0.0.zip"
MAESTRO = f"{BUCKET}/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
MAESTRO_CSV = f"{BUCKET}/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.csv"
NSYNTH = (
    f"{BUCKET}/download.magenta.tensorflow.org/datasets/nsynth/"
    "nsynth-test.jsonwav.tar.gz"
)
ZENODO = "https://zenodo.org/api/records"
GUITARSET = (
    f"{ZENODO}/3371780/files/audio_mono-mic.zip/content",
    "275966d6610ac34999b58426beb119c3",
)
VOCALSET = (
    f"{ZENODO}/1193957/files/VocalSet.zip/content",
    "c44f60d34b8724b9a6f6d15e0a3158a9",
)


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as resp:
            self.size = int(resp.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(buffer)) - 1
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _open_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpFile(url), 2 << 20))


def _read_head(archive: zipfile.ZipFile, name: str, seconds: float):
    """Decode only the first ``seconds`` of a PCM WAV member."""
    with archive.open(name) as member:
        raw = member.read(int(seconds * 48000 * 6) + 8192)
    fmt, data = raw.find(b"fmt "), raw.find(b"data")
    if fmt < 0 or data < 0:
        return None
    channels = int.from_bytes(raw[fmt + 10 : fmt + 12], "little")
    rate = int.from_bytes(raw[fmt + 12 : fmt + 16], "little")
    width = int.from_bytes(raw[fmt + 22 : fmt + 24], "little") // 8
    if width not in (2, 3):
        return None
    body = raw[data + 8 :][: int(seconds * rate) * channels * width]
    body = body[: len(body) - len(body) % (width * channels)]
    samples = np.frombuffer(body, np.uint8).reshape(-1, width)
    # The top two bytes of a little-endian sample are its 16-bit version.
    audio = samples[:, width - 2 :].copy().view("<i2").reshape(-1, channels)
    return audio, rate


def _slug(text: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]
    return f"{base}-{hashlib.sha1(text.encode()).hexdigest()[:6]}"


def fetch_groove(out: Path, per_drummer: int, seconds: float, rng) -> int:
    archive = _open_zip(GROOVE)
    by_drummer: dict[str, list[str]] = defaultdict(list)
    for info in archive.infolist():
        if info.filename.endswith(".wav") and info.file_size > 12 * 44100 * 2:
            by_drummer[info.filename.split("/")[1]].append(info.filename)
    count = 0
    for drummer, names in sorted(by_drummer.items()):
        for name in rng.permutation(sorted(names))[:per_drummer]:
            got = _read_head(archive, str(name), seconds)
            if got is None:
                continue
            dest = out / "drums" / drummer / f"{_slug(str(name))}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dest), *got)
            count += 1
    return count


def fetch_maestro(out: Path, pieces: int, seconds: float, rng) -> int:
    with urllib.request.urlopen(MAESTRO_CSV, timeout=60) as resp:
        rows = list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))
    # The same composition recurs across performers, so it is the split group.
    by_piece: dict[str, dict] = {}
    for row in rows:
        key = f"{row['canonical_composer']} {row['canonical_title']}"
        by_piece.setdefault(key, row)
    archive = _open_zip(MAESTRO)
    count = 0
    for key in rng.permutation(sorted(by_piece))[:pieces]:
        name = f"maestro-v3.0.0/{by_piece[str(key)]['audio_filename']}"
        got = _read_head(archive, name, seconds)
        if got is None:
            continue
        dest = out / "piano" / _slug(str(key)) / "excerpt.wav"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), *got)
        count += 1
    return count


def fetch_nsynth(out: Path, phrases: int, seconds: float, rng) -> int:
    """Assemble single recorded notes into short phrases, one group per instrument."""
    notes: dict[str, list[tuple[str, int]]] = defaultdict(list)
    audio: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    with (
        urllib.request.urlopen(NSYNTH, timeout=300) as resp,
        tarfile.open(fileobj=resp, mode="r|gz") as tar,
    ):
        for member in tar:
            handle = tar.extractfile(member) if member.isfile() else None
            if handle is None:
                continue
            if member.name.endswith("examples.json"):
                meta = json.load(handle)
            elif member.name.endswith(".wav"):
                x, _ = sf.read(io.BytesIO(handle.read()), dtype="float32")
                audio[Path(member.name).stem] = x
    for key, info in meta.items():
        if key in audio and 28 <= int(info["pitch"]) <= 88:
            notes[str(info["instrument_str"])].append((key, int(info["pitch"])))
    rate, count = 16000, 0
    for instrument, items in sorted(notes.items()):
        if len(items) < 12:
            continue
        for index in range(phrases):
            mix = np.zeros(int(seconds * rate) + 5 * rate, dtype=np.float32)
            t, step = 0.0, float(rng.uniform(0.15, 0.6))
            while t < seconds:
                key, _ = items[int(rng.integers(len(items)))]
                note = audio[key][: int(rng.uniform(0.1, 2.0) * rate)].copy()
                fade = min(len(note), 400)
                note[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
                at = int(t * rate)
                mix[at : at + len(note)] += note * float(rng.uniform(0.2, 1.0))
                t += step * float(rng.choice([1, 1, 1, 2, 4]))
            mix = mix[: int(seconds * rate)]
            mix *= 0.5 / max(float(np.max(np.abs(mix))), 1e-6)
            dest = out / "instruments" / instrument / f"phrase_{index}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dest), mix, rate, subtype="PCM_16")
            count += 1
    return count


def _download(source: tuple[str, str], folder: Path) -> zipfile.ZipFile:
    """Fetch a whole archive once; Zenodo throttles many small range requests."""
    url, md5 = source
    dest = folder / url.split("/")[-2]
    if not dest.exists():
        folder.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=300) as resp, partial.open("wb") as fh:
            shutil.copyfileobj(resp, fh, 1 << 20)
        partial.replace(dest)
    with dest.open("rb") as fh:
        if hashlib.file_digest(fh, "md5").hexdigest() != md5:
            raise SystemExit(f"{dest} is damaged. Delete it and run this again.")
    return zipfile.ZipFile(dest)


def _extract_people(
    archive: zipfile.ZipFile,
    person_of: re.Pattern[str],
    folder: Path,
    per_person: int,
    seconds: float,
    rng,
) -> int:
    """Copy clips of 5 s or more, chosen evenly across players or singers."""
    by_person: dict[str, list[str]] = defaultdict(list)
    for info in archive.infolist():
        name = info.filename
        found = person_of.search(name)
        # Names starting with "." or "_" are macOS leftovers, not recordings.
        if found and name.endswith(".wav") and Path(name).name[0] not in "._":
            by_person[found[1]].append(name)
    count = 0
    for person, names in sorted(by_person.items()):
        kept = 0
        for name in rng.permutation(sorted(names)):
            if kept == per_person:
                break
            audio, rate = sf.read(io.BytesIO(archive.read(str(name))), always_2d=True)
            if len(audio) < 5 * rate:
                continue
            dest = folder / person / f"{_slug(Path(str(name)).stem)}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dest), audio[: int(seconds * rate)], rate, subtype="PCM_16")
            kept += 1
        count += kept
    return count


def fetch_guitarset(out: Path, per_player: int, seconds: float, rng, downloads) -> int:
    return _extract_people(
        _download(GUITARSET, downloads),
        re.compile(r"(?:^|/)(\d\d)_"),
        out / "guitar",
        per_player,
        seconds,
        rng,
    )


def fetch_vocalset(out: Path, per_singer: int, seconds: float, rng, downloads) -> int:
    return _extract_people(
        _download(VOCALSET, downloads),
        re.compile(r"/((?:fe)?male\d+)/(?!spoken)"),
        out / "vocals",
        per_singer,
        seconds,
        rng,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/real_audio")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--drum-clips", type=int, default=10, help="per drummer")
    parser.add_argument("--piano-pieces", type=int, default=60)
    parser.add_argument("--phrases", type=int, default=2, help="per NSynth instrument")
    parser.add_argument("--guitar-clips", type=int, default=60, help="per player")
    parser.add_argument("--vocal-clips", type=int, default=30, help="per singer")
    parser.add_argument(
        "--downloads", default="data/downloads", help="kept archives (2.7 GB)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--families",
        nargs="+",
        default=["drums", "piano", "instruments", "guitar", "vocals"],
    )
    args = parser.parse_args(argv)
    out = Path(args.out)
    downloads = Path(args.downloads)
    jobs = [
        ("drums", fetch_groove, args.drum_clips),
        ("piano", fetch_maestro, args.piano_pieces),
        ("instruments", fetch_nsynth, args.phrases),
        ("guitar", partial(fetch_guitarset, downloads=downloads), args.guitar_clips),
        ("vocals", partial(fetch_vocalset, downloads=downloads), args.vocal_clips),
    ]
    for family, fetch, amount in jobs:
        if family not in args.families:
            continue
        rng = np.random.default_rng(args.seed)
        print(f"{family}: {fetch(out, amount, args.seconds, rng)} clips", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
