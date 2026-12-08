"""Minimal CLI entrypoint."""

from __future__ import annotations

import argparse

from mixing_plugin_decoder import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mpd",
        description=(
            "Mixing Plugin Decoder — estimate plugin settings from a song WAV "
            "and a selected plugin chain (ST-ITO research scaffold)."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("info", help="Print package info")
    args = parser.parse_args(argv)
    if args.command == "info" or args.command is None:
        print(f"mixing-plugin-decoder {__version__}")
        print("See docs/SETUP.md for reproduction steps.")
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
