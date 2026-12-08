#!/usr/bin/env python3
"""Render dry/wet pairs and write a CSV manifest (audio stays on disk, untracked)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import (  # noqa: E402
    get_data_root,
    load_env,
    load_yaml,
)
from mixing_plugin_decoder.data.quality import run_data_quality_checks  # noqa: E402
from mixing_plugin_decoder.data.render import (  # noqa: E402
    render_aalto_dataset,
    render_musdb_dataset,
    render_synthetic_dataset,
    write_render_manifest,
)
from mixing_plugin_decoder.plugins.chain import chain_from_config  # noqa: E402


def main() -> int:
    load_env()
    parser = argparse.ArgumentParser(
        description="Render dry/wet pairs from synthetic, MUSDB, or Aalto sources."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic clips (default when no --from-* flag).",
    )
    parser.add_argument(
        "--from-musdb",
        action="store_true",
        help="Render pedalboard FX onto local MUSDB18-HQ mixtures.",
    )
    parser.add_argument(
        "--from-aalto",
        action="store_true",
        help="Build a manifest from Aalto dry/wet tape pairs.",
    )
    parser.add_argument(
        "--aalto-apply-chain",
        action="store_true",
        help="With --from-aalto, also render a known pedalboard chain on dry input.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override MPD_DATA_ROOT / config data.root for MUSDB/Aalto discovery.",
    )
    parser.add_argument(
        "--limit-songs",
        type=int,
        default=None,
        help="Cap MUSDB songs (smoke / quick runs).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap Aalto pairs (smoke / quick runs).",
    )
    parser.add_argument(
        "--write-audio",
        action="store_true",
        help="Write dry/wet WAV pairs under data/renders/ (gitignored).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Manifest CSV path (default from config data.manifest).",
    )
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    plugins_cfg = cfg.get("plugins") or load_yaml("configs/plugins_pedalboard.yaml")[
        "plugins"
    ]
    chain = chain_from_config(plugins_cfg)
    sample_rate = int(cfg.get("sample_rate", 44100))
    seed = int(cfg.get("seed", 0))
    data_cfg = cfg.get("data", {}) or {}
    data_root = Path(args.data_root or get_data_root(data_cfg.get("root", "data")))

    write_audio_dir = None
    if args.write_audio:
        write_audio_dir = Path(data_cfg.get("renders_dir", "data/renders"))

    if args.from_musdb:
        frame = render_musdb_dataset(
            chain,
            data_root,
            clips_per_song=int(data_cfg.get("clips_per_song", 2)),
            seconds=float(data_cfg.get("clip_seconds", 4.0)),
            sample_rate=sample_rate,
            seed=seed,
            stem=str(data_cfg.get("musdb_stem", "mixture")),
            limit_songs=args.limit_songs,
            write_audio_dir=write_audio_dir,
        )
    elif args.from_aalto:
        frame = render_aalto_dataset(
            data_root,
            chain=chain,
            sample_rate=sample_rate,
            limit=args.limit,
            apply_chain=bool(args.aalto_apply_chain),
            seed=seed,
            write_audio_dir=write_audio_dir if args.aalto_apply_chain else None,
        )
    else:
        # Synthetic default (also used when --synthetic is passed).
        _ = args.synthetic
        frame = render_synthetic_dataset(
            chain,
            song_ids=[f"song_{i:03d}" for i in range(10)],
            clips_per_song=int(data_cfg.get("clips_per_song", 2)),
            seconds=float(data_cfg.get("clip_seconds", 1.0)),
            sample_rate=sample_rate,
            seed=seed,
        )

    param_cols = [c for c in frame.columns if c.startswith("param::")]
    report = run_data_quality_checks(frame, param_cols=param_cols)
    out = Path(args.out or data_cfg.get("manifest", "data/manifests/renders.csv"))
    write_render_manifest(frame, out)
    quality_path = out.with_suffix(".quality.json")
    quality_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(frame)} rows) source={frame['source'].iloc[0] if len(frame) else 'empty'}")
    print(f"data quality ok={report.ok} warnings={report.warnings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
