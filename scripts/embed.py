#!/usr/bin/env python3
"""Compute embeddings for rendered pairs (manifest-driven scaffold)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import load_yaml  # noqa: E402
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    name = cfg.get("embedding", {}).get("name", "mel_stats")
    embedder = get_embedding_backend(name)
    sr = int(cfg.get("sample_rate", 44100))
    audio = make_synthetic_clip(seconds=0.5, sample_rate=sr, kind="mix", seed=0)
    vec = embedder.embed(audio, sr)
    out = Path("outputs/embeddings/sample_embedding.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"backend": embedder.name, "dim": int(vec.size), "preview": vec[:8].tolist()}),
        encoding="utf-8",
    )
    print(f"backend={embedder.name} dim={vec.size} wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
