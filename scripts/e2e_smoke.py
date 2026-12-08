#!/usr/bin/env python3
"""End-to-end smoke path: sync-ready checks, bridge dry-run, synthetic estimation.

Uses pedalboard built-ins only (no Waves/FabFilter). Checkpoints are optional;
embedding falls back to mel_stats when weights are absent.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import (  # noqa: E402
    get_checkpoint_root,
    load_env,
)
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import (  # noqa: E402
    ITOConfig,
    compare_true_vs_estimated,
    run_ito,
)
from mixing_plugin_decoder.evaluation.identifiable import filter_identifiable  # noqa: E402
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec  # noqa: E402


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd))
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        text=True,
        check=check,
    )


def _checkpoint_status() -> dict[str, bool]:
    root = get_checkpoint_root()
    return {
        "afx_rep": (root / "afx_rep.pt").exists(),
        "clap": (root / "clap.pt").exists(),
    }


def _write_bridge_request(path: Path, dry: Path, target: Path) -> None:
    payload = {
        "optimizer": "random",
        "budget": 24,
        "embedding": "mel_stats",
        "session": {
            "song_id": "e2e_smoke",
            "sample_rate": 44100,
            "dry_wav": str(dry),
            "target_wav": str(target),
            "chain": [
                {
                    "name": "compressor",
                    "source": "pedalboard",
                    "parameters": [
                        {
                            "id": "threshold_db",
                            "min": -40.0,
                            "max": 0.0,
                            "value": -18.0,
                        },
                        {
                            "id": "ratio",
                            "min": 1.0,
                            "max": 20.0,
                            "value": 4.0,
                        },
                    ],
                },
                {
                    "name": "reverb",
                    "source": "pedalboard",
                    "parameters": [
                        {"id": "room_size", "min": 0.0, "max": 1.0, "value": 0.35},
                        {"id": "wet_level", "min": 0.0, "max": 1.0, "value": 0.25},
                        {"id": "dry_level", "min": 0.0, "max": 1.0, "value": 0.8},
                        {"id": "damping", "min": 0.0, "max": 1.0, "value": 0.4},
                        {"id": "width", "min": 0.0, "max": 1.0, "value": 1.0},
                        {"id": "freeze_mode", "min": 0.0, "max": 1.0, "value": 0.0},
                    ],
                },
            ],
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_estimation(out_dir: Path, budget: int, embedding: str) -> dict:
    sample_rate = 44100
    chain = PluginChain(
        plugins=[
            PluginSpec(name="compressor"),
            PluginSpec(name="reverb"),
        ]
    )
    dry = make_synthetic_clip(seconds=0.75, sample_rate=sample_rate, kind="mix", seed=7)
    rng = np.random.default_rng(11)
    true = chain.sample_random_params(rng)
    target = chain.render(dry, sample_rate, true)

    ckpt = get_checkpoint_root()
    emb_kwargs: dict = {}
    if embedding == "afx_rep":
        emb_kwargs["checkpoint"] = ckpt / "afx_rep.pt"
    elif embedding == "clap":
        emb_kwargs["checkpoint"] = ckpt / "clap.pt"
    embedder = get_embedding_backend(embedding, **emb_kwargs)

    result = run_ito(
        dry,
        target,
        chain,
        embedder,
        sample_rate,
        ITOConfig(optimizer="random", budget=budget, seed=0),
    )
    rows = compare_true_vs_estimated(chain, true, result.best_params)
    identifiable, skipped = filter_identifiable(rows, chain)

    # Also exercise the C++/UI bridge entrypoint with real WAV files.
    import soundfile as sf

    dry_wav = out_dir / "dry.wav"
    target_wav = out_dir / "target.wav"
    sf.write(str(dry_wav), dry, sample_rate)
    sf.write(str(target_wav), target, sample_rate)
    req_path = out_dir / "bridge_request.json"
    bridge_out = out_dir / "bridge_result.json"
    _write_bridge_request(req_path, dry_wav, target_wav)
    _run(
        [
            sys.executable,
            str(ROOT / "scripts" / "estimate_from_request.py"),
            "--request-json",
            str(req_path),
            "--output-json",
            str(bridge_out),
        ]
    )
    bridge = json.loads(bridge_out.read_text(encoding="utf-8"))

    summary = {
        "ok": True,
        "embedding": embedding,
        "embedding_fallback": getattr(embedder, "_using_fallback", None),
        "checkpoints": _checkpoint_status(),
        "ito": {
            "optimizer": result.optimizer,
            "budget": budget,
            "best_loss": result.best_loss,
            "true_vs_estimated": rows,
            "identifiable_count": len(identifiable),
            "non_identifiable": [r["parameter"] for r in skipped],
        },
        "bridge": {
            "ok": bridge.get("ok"),
            "best_loss": bridge.get("best_loss"),
            "identifiable_count": bridge.get("identifiable_count"),
        },
        "plugins": {
            "used": ["compressor", "reverb"],
            "source": "pedalboard",
            "waves_fabfilter": "local-only via .env (skipped in smoke)",
        },
        "caveat": (
            "Smoke path uses synthetic clips + pedalboard. Do not treat results "
            "as evidence that reverse-engineering works on real commercial mixes."
        ),
    }
    (out_dir / "e2e_smoke_result.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description="Mixing Plugin Decoder e2e smoke")
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip pytest (still runs estimation + bridge).",
    )
    parser.add_argument(
        "--download-smoke-checkpoints",
        action="store_true",
        help="Download AFx-Rep (~1.16 GiB) before estimation.",
    )
    parser.add_argument(
        "--embedding",
        default="mel_stats",
        choices=["mel_stats", "afx_rep", "clap"],
        help="Embedding backend (falls back to mel_stats without weights).",
    )
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument(
        "--out-dir",
        default="outputs/e2e_smoke",
        help="Gitignored output directory for WAVs + JSON.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.download_smoke_checkpoints:
        code = _run(
            [
                sys.executable,
                str(ROOT / "scripts" / "download_assets.py"),
                "--smoke",
            ],
            check=False,
        ).returncode
        if code != 0:
            return code

    if not args.skip_tests:
        _run([sys.executable, "-m", "pytest"])

    summary = run_estimation(out_dir, budget=args.budget, embedding=args.embedding)
    print(json.dumps(summary, indent=2))
    print(f"e2e_smoke: ok -> {out_dir / 'e2e_smoke_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
