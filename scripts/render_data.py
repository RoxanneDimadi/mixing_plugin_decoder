#!/usr/bin/env python3
"""Render dry/wet pairs and write a CSV manifest (audio stays on disk, untracked)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import load_yaml  # noqa: E402
from mixing_plugin_decoder.data.quality import run_data_quality_checks  # noqa: E402
from mixing_plugin_decoder.data.render import (  # noqa: E402
    render_synthetic_dataset,
    write_render_manifest,
)
from mixing_plugin_decoder.plugins.chain import chain_from_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Render synthetic clips (default when MUSDB is absent).",
    )
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    plugins_cfg = cfg.get("plugins") or load_yaml("configs/plugins_pedalboard.yaml")[
        "plugins"
    ]
    chain = chain_from_config(plugins_cfg)
    sample_rate = int(cfg.get("sample_rate", 44100))
    seed = int(cfg.get("seed", 0))

    # Full MUSDB rendering is documented in docs/SETUP.md; scaffold uses synthetic.
    frame = render_synthetic_dataset(
        chain,
        song_ids=[f"song_{i:03d}" for i in range(10)],
        clips_per_song=int(cfg.get("data", {}).get("clips_per_song", 2)),
        seconds=float(cfg.get("data", {}).get("clip_seconds", 1.0)),
        sample_rate=sample_rate,
        seed=seed,
    )
    param_cols = [c for c in frame.columns if c.startswith("param::")]
    report = run_data_quality_checks(frame, param_cols=param_cols)
    out = Path(cfg.get("data", {}).get("manifest", "data/manifests/renders.csv"))
    write_render_manifest(frame, out)
    quality_path = out.with_suffix(".quality.json")
    quality_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(frame)} rows)")
    print(f"data quality ok={report.ok} warnings={report.warnings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
