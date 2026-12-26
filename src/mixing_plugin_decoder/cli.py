"""CLI entrypoint for downloads, estimation, and package info."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from mixing_plugin_decoder import __version__

ROOT = Path(__file__).resolve().parents[2]


def _run_script(script: str, argv: list[str]) -> int:
    cmd = [sys.executable, str(ROOT / "scripts" / script), *argv]
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=str(ROOT), check=False).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mpd",
        description=(
            "Mixing Plugin Decoder — estimate mixer/plugin settings from a song "
            "WAV and a selected (or auto-proposed) plugin chain."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Print package info")

    p_dl = sub.add_parser(
        "download",
        help="Inventory / download checkpoints and train the local regressor",
    )
    p_dl.add_argument("--inventory", action="store_true")
    p_dl.add_argument("--smoke", action="store_true")
    p_dl.add_argument("--ensure-regressor", action="store_true")
    p_dl.add_argument("--with-clap", action="store_true")
    p_dl.add_argument("--with-musdb", action="store_true")
    p_dl.add_argument("--json", action="store_true")
    p_dl.add_argument("--force", action="store_true")
    p_dl.add_argument("--only", nargs="+")

    p_est = sub.add_parser(
        "estimate",
        help="Run the JSON bridge estimator (same path as the VST UI)",
    )
    p_est.add_argument("--request-json", required=True)
    p_est.add_argument("--output-json", required=True)
    p_est.add_argument("--allow-vst3", action="store_true")
    p_est.add_argument("--propose-effects", action="store_true")
    p_est.add_argument("--regressor-checkpoint", default=None)

    p_train = sub.add_parser(
        "train-regressor",
        help="Train and save the pedalboard parameter regressor",
    )
    p_train.add_argument("--config", default="configs/regressor.yaml")
    p_train.add_argument("--checkpoint", default=None)
    p_train.add_argument("--epochs", type=int, default=None)

    p_e2e = sub.add_parser("e2e-smoke", help="Run the synthetic end-to-end smoke path")
    p_e2e.add_argument("--skip-tests", action="store_true")
    p_e2e.add_argument("--download-smoke-checkpoints", action="store_true")
    p_e2e.add_argument("--budget", type=int, default=32)

    args = parser.parse_args(argv)
    if args.command in {None, "info"}:
        print(f"mixing-plugin-decoder {__version__}")
        print("Commands: info | download | estimate | train-regressor | e2e-smoke")
        print("See docs/SETUP.md and docs/DATA_DOWNLOADS.md.")
        return 0

    if args.command == "download":
        forwarded: list[str] = []
        if args.inventory:
            forwarded.append("--inventory")
        if args.smoke:
            forwarded.append("--smoke")
        if args.ensure_regressor:
            forwarded.append("--ensure-regressor")
        if args.with_clap:
            forwarded.append("--with-clap")
        if args.with_musdb:
            forwarded.append("--with-musdb")
        if args.json:
            forwarded.append("--json")
        if args.force:
            forwarded.append("--force")
        if args.only:
            forwarded.extend(["--only", *args.only])
        return _run_script("download_assets.py", forwarded)

    if args.command == "estimate":
        forwarded = [
            "--request-json",
            args.request_json,
            "--output-json",
            args.output_json,
        ]
        if args.allow_vst3:
            forwarded.append("--allow-vst3")
        if args.propose_effects:
            forwarded.append("--propose-effects")
        if args.regressor_checkpoint:
            forwarded.extend(["--regressor-checkpoint", args.regressor_checkpoint])
        return _run_script("estimate_from_request.py", forwarded)

    if args.command == "train-regressor":
        forwarded = ["--config", args.config]
        if args.checkpoint:
            forwarded.extend(["--checkpoint", args.checkpoint])
        if args.epochs is not None:
            forwarded.extend(["--epochs", str(args.epochs)])
        return _run_script("train_regressor.py", forwarded)

    if args.command == "e2e-smoke":
        forwarded = []
        if args.skip_tests:
            forwarded.append("--skip-tests")
        if args.download_smoke_checkpoints:
            forwarded.append("--download-smoke-checkpoints")
        forwarded.extend(["--budget", str(args.budget)])
        return _run_script("e2e_smoke.py", forwarded)

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
