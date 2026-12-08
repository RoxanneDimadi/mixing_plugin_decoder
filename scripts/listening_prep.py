#!/usr/bin/env python3
"""Prepare listening-test metadata (no audio committed)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import load_yaml  # noqa: E402
from mixing_plugin_decoder.evaluation.rq3_listening import listening_protocol  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    out = Path("outputs/listening/protocol.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": listening_protocol(),
        "config_sample_rate": cfg.get("sample_rate"),
        "audio_dir_hint": "outputs/listening/audio (create locally; gitignored)",
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
