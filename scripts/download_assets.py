#!/usr/bin/env python3
"""Download allowed model assets into gitignored paths (size-gated).

Inventory first with --inventory. Default smoke path stays under 30 GB
(checkpoints only; MUSDB18-HQ is optional and opt-in).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, get_data_root, load_env  # noqa: E402

# Hard stop before any download set exceeding this budget.
MAX_DOWNLOAD_BYTES = 30 * 1024**3


@dataclass(frozen=True)
class Asset:
    key: str
    label: str
    url: str
    dest_rel: str
    size_bytes: int
    group: str  # smoke | optional_checkpoint | optional_data
    notes: str


# Sizes from Hugging Face / Zenodo listings (approximate remote content-length).
ASSETS: list[Asset] = [
    Asset(
        key="afx_rep",
        label="AFx-Rep (ST-ITO) checkpoint",
        url="https://huggingface.co/csteinmetz1/afx-rep/resolve/main/afx-rep.ckpt",
        dest_rel="afx_rep.pt",
        size_bytes=1_156_477_784,  # measured from HF afx-rep.ckpt download
        group="smoke",
        notes="Primary effects-aware encoder weights (csteinmetz1/afx-rep).",
    ),
    Asset(
        key="clap",
        label="LAION-CLAP music checkpoint",
        url=(
            "https://huggingface.co/lukewys/laion_clap/resolve/main/"
            "music_audioset_epoch_15_esc_90.14.pt"
        ),
        dest_rel="clap.pt",
        size_bytes=2_352_471_003,  # 2.35 GB
        group="optional_checkpoint",
        notes="Optional baseline embedding; smoke works with mel_stats without this.",
    ),
    Asset(
        key="beats",
        label="BEATs (ST-ITO companion)",
        url=(
            "https://huggingface.co/csteinmetz1/afx-rep/resolve/main/"
            "BEATs_iter3_plus_AS2M.pt"
        ),
        dest_rel="BEATs_iter3_plus_AS2M.pt",
        size_bytes=361_000_000,
        group="optional_checkpoint",
        notes="Optional companion weight from the afx-rep HF repo.",
    ),
    Asset(
        key="fxencoder",
        label="FXencoder_ps (ST-ITO companion)",
        url="https://huggingface.co/csteinmetz1/afx-rep/resolve/main/FXencoder_ps.pt",
        dest_rel="FXencoder_ps.pt",
        size_bytes=326_000_000,
        group="optional_checkpoint",
        notes="Optional companion weight from the afx-rep HF repo.",
    ),
    Asset(
        key="musdb18hq",
        label="MUSDB18-HQ (full dataset zip)",
        url="https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1",
        dest_rel="musdb18hq.zip",
        size_bytes=22_700_000_000,  # 22.7 GB
        group="optional_data",
        notes=(
            "Research license — read https://sigsep.github.io/datasets/musdb.html "
            "before download. Not part of the smoke path; synthetic clips are enough."
        ),
    ),
    Asset(
        key="regressor",
        label="Pedalboard parameter regressor (local train)",
        url="local://train_regressor",
        dest_rel="regressor.pt",
        size_bytes=2_000_000,  # tiny MLP; trained locally, not fetched remotely
        group="smoke",
        notes=(
            "Direct dry/target→params MLP for the default compressor+reverb pedalboard chain. "
            "Created with `scripts/train_regressor.py` / `--ensure-regressor` "
            "(no remote download)."
        ),
    ),
]


def _fmt_bytes(n: int) -> str:
    gib = n / (1024**3)
    if gib >= 1:
        return f"{gib:.2f} GiB ({n:,} bytes)"
    mib = n / (1024**2)
    return f"{mib:.1f} MiB ({n:,} bytes)"


def _select_assets(args: argparse.Namespace) -> list[Asset]:
    by_key = {a.key: a for a in ASSETS}
    selected: list[Asset] = []
    if args.smoke or args.all_smoke_checkpoints:
        selected.append(by_key["afx_rep"])
    if args.with_clap or args.all_smoke_checkpoints:
        selected.append(by_key["clap"])
    if args.with_companions:
        selected.extend([by_key["beats"], by_key["fxencoder"]])
    if args.with_musdb:
        selected.append(by_key["musdb18hq"])
    if args.ensure_regressor:
        selected.append(by_key["regressor"])
    if args.only:
        selected = [by_key[k] for k in args.only]
    # De-dupe preserving order
    seen: set[str] = set()
    out: list[Asset] = []
    for a in selected:
        if a.key not in seen:
            seen.add(a.key)
            out.append(a)
    return out


def _ensure_regressor(dest: Path, force: bool) -> None:
    """Train the baseline regressor locally when missing (or when --force)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"skip (exists): {dest}")
        return
    print(f"training local regressor -> {dest}")
    code = subprocess_run_train(dest)
    if code != 0:
        raise SystemExit(f"regressor training failed with exit code {code}")
    if not dest.exists():
        raise SystemExit(f"regressor training did not write {dest}")
    print(f"  wrote {dest} ({_fmt_bytes(dest.stat().st_size)})")


def subprocess_run_train(dest: Path) -> int:
    import subprocess

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_regressor.py"),
        "--checkpoint",
        str(dest),
    ]
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(ROOT), check=False).returncode


def inventory_table(assets: list[Asset] | None = None) -> str:
    rows = assets if assets is not None else ASSETS
    lines = [
        "| Key | Group | Approx size | Destination |",
        "|-----|-------|-------------|-------------|",
    ]
    total = 0
    for a in rows:
        total += a.size_bytes
        dest_root = (
            get_data_root() if a.group == "optional_data" else get_checkpoint_root()
        )
        dest = dest_root / a.dest_rel
        lines.append(
            f"| `{a.key}` | {a.group} | {_fmt_bytes(a.size_bytes)} | `{dest}` |"
        )
    lines.append("")
    lines.append(f"**Selected / listed total:** {_fmt_bytes(total)}")
    lines.append(f"**Hard limit:** {_fmt_bytes(MAX_DOWNLOAD_BYTES)}")
    return "\n".join(lines)


def _dest_for(asset: Asset) -> Path:
    if asset.group == "optional_data":
        return get_data_root() / asset.dest_rel
    return get_checkpoint_root() / asset.dest_rel


def _download(asset: Asset, dest: Path, force: bool) -> None:
    if asset.url.startswith("local://"):
        _ensure_regressor(dest, force=force)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"skip (exists): {dest}")
    else:
        tmp = dest.with_suffix(dest.suffix + ".partial")
        print(f"downloading {asset.label}")
        print(f"  url:  {asset.url}")
        print(f"  dest: {dest}")
        print(f"  size: {_fmt_bytes(asset.size_bytes)}")
        try:
            with urllib.request.urlopen(asset.url, timeout=120) as resp, tmp.open(
                "wb"
            ) as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
        except urllib.error.HTTPError as exc:
            if tmp.exists():
                tmp.unlink()
            raise SystemExit(f"download failed for {asset.key}: HTTP {exc.code}") from exc
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise
        tmp.replace(dest)
        print(f"  wrote {dest} ({_fmt_bytes(dest.stat().st_size)})")

    # AFx-Rep needs the Lightning config beside the weights for Cnn14 hyperparameters.
    if asset.key == "afx_rep":
        _download_afx_config(dest.parent, force=force)


def _download_afx_config(ckpt_dir: Path, force: bool) -> None:
    url = "https://huggingface.co/csteinmetz1/afx-rep/resolve/main/config.yaml"
    dest = ckpt_dir / "config.yaml"
    if dest.exists() and not force:
        print(f"skip (exists): {dest}")
        return
    tmp = dest.with_suffix(".yaml.partial")
    print(f"downloading AFx-Rep config.yaml -> {dest}")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    tmp.replace(dest)
    print(f"  wrote {dest} ({_fmt_bytes(dest.stat().st_size)})")


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(
        description="Inventory / download Mixing Plugin Decoder assets (≤30 GB gate)."
    )
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="Print sizes for all known assets (or selected) and exit without downloading.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Select AFx-Rep only (~1.16 GiB) for the default smoke path.",
    )
    parser.add_argument(
        "--all-smoke-checkpoints",
        action="store_true",
        help="Select AFx-Rep + CLAP (~3.51 GiB).",
    )
    parser.add_argument(
        "--with-clap",
        action="store_true",
        help="Include LAION-CLAP music checkpoint (~2.35 GiB).",
    )
    parser.add_argument(
        "--with-companions",
        action="store_true",
        help="Include optional BEATs + FXencoder companions (~0.7 GiB).",
    )
    parser.add_argument(
        "--with-musdb",
        action="store_true",
        help="Include full MUSDB18-HQ zip (~22.7 GiB). Opt-in only; not smoke.",
    )
    parser.add_argument(
        "--ensure-regressor",
        action="store_true",
        help="Train/save the local pedalboard parameter regressor (~2 MiB).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[a.key for a in ASSETS],
        help="Download only these asset keys.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if destination exists.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable inventory JSON.",
    )
    args = parser.parse_args(argv)

    selected = _select_assets(args)
    listing = selected if selected else ASSETS
    total = sum(a.size_bytes for a in listing)

    if args.json:
        payload = {
            "max_download_bytes": MAX_DOWNLOAD_BYTES,
            "total_bytes": total,
            "under_limit": total <= MAX_DOWNLOAD_BYTES,
            "assets": [
                {
                    "key": a.key,
                    "label": a.label,
                    "group": a.group,
                    "size_bytes": a.size_bytes,
                    "url": a.url,
                    "dest": str(_dest_for(a)),
                    "notes": a.notes,
                }
                for a in listing
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print("# Mixing Plugin Decoder — download inventory\n")
        print(inventory_table(listing))
        print()
        for a in listing:
            print(f"- {a.key}: {a.notes}")

    if args.inventory or not selected:
        if not selected and not args.inventory:
            print(
                "\nNo download selection. Pass --smoke / --all-smoke-checkpoints / "
                "--with-clap / --with-musdb / --ensure-regressor / --only, or --inventory."
            )
        return 0

    if total > MAX_DOWNLOAD_BYTES:
        print(
            f"\nREFUSING DOWNLOAD: planned {_fmt_bytes(total)} exceeds "
            f"{_fmt_bytes(MAX_DOWNLOAD_BYTES)}. Ask for approval before proceeding.",
            file=sys.stderr,
        )
        return 2

    print(f"\nPlanned download total: {_fmt_bytes(total)} (under limit).")
    for asset in selected:
        _download(asset, _dest_for(asset), force=args.force)
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
