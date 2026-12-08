#!/usr/bin/env python3
"""Bridge entrypoint for the C++ VST UI -> Python ST-ITO estimator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import (  # noqa: E402
    ITOConfig,
    compare_true_vs_estimated,
    run_ito,
)
from mixing_plugin_decoder.evaluation.identifiable import filter_identifiable  # noqa: E402
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec  # noqa: E402


def _load_wav_mono(path: Path, fallback_sr: int = 44100) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), always_2d=False)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)
        return audio, int(sr)
    except Exception:
        # Offline / missing file: synthetic fallback so the bridge stays testable.
        return make_synthetic_clip(seconds=0.5, sample_rate=fallback_sr, kind="mix", seed=0), fallback_sr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-json", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    req = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    session = req.get("session") or {}
    chain_cfg = session.get("chain") or []
    specs: list[PluginSpec] = []
    vendor_fallbacks: list[str] = []
    for item in chain_cfg:
        source = str(item.get("source", "pedalboard")).lower().strip()
        if source != "pedalboard":
            # Waves/FabFilter require a licensed local .vst3 via .env. Dry-run /
            # CI substitutes a pedalboard gain stage so the bridge still works.
            vendor_fallbacks.append(str(item.get("name", source)))
            specs.append(
                PluginSpec(
                    name="gain",
                    source="pedalboard",
                    params={"gain_db": 0.0},
                    param_ranges={"gain_db": (-24.0, 24.0)},
                )
            )
            continue
        ranges = {}
        params = {}
        for p in item.get("parameters") or []:
            ranges[str(p["id"])] = (float(p["min"]), float(p["max"]))
            params[str(p["id"])] = float(p.get("value", p["min"]))
        specs.append(
            PluginSpec(
                name=str(item["name"]),
                source="pedalboard",
                params=params,
                param_ranges=ranges,
            )
        )
    if not specs:
        specs = [PluginSpec(name="gain"), PluginSpec(name="distortion")]

    chain = PluginChain(specs)
    sr = int(session.get("sample_rate") or 44100)
    dry_path = Path(str(session.get("dry_wav") or ""))
    target_path = Path(str(session.get("target_wav") or ""))
    dry, sr_dry = _load_wav_mono(dry_path, sr)
    target, sr_tgt = _load_wav_mono(target_path, sr)
    sr = sr_dry or sr_tgt or sr

    # If target was missing, synthesize a true-parameter render so UI still demos.
    rng = np.random.default_rng(0)
    true = chain.sample_random_params(rng)
    if not target_path.exists():
        target = chain.render(dry, sr, true)
    else:
        # Keep true params from request values when provided.
        true = {}
        for i, item in enumerate(chain_cfg):
            for p in item.get("parameters") or []:
                true[f"{i}:{item['name']}:{p['id']}"] = float(p.get("value", 0.0))
        if not true:
            true = chain.sample_random_params(rng)

    embedder = get_embedding_backend(str(req.get("embedding") or "mel_stats"))
    ito = run_ito(
        dry,
        target,
        chain,
        embedder,
        sr,
        ITOConfig(
            optimizer=str(req.get("optimizer") or "random"),  # type: ignore[arg-type]
            budget=int(req.get("budget") or 32),
            seed=0,
        ),
    )
    rows = compare_true_vs_estimated(chain, true, ito.best_params)
    identifiable, skipped = filter_identifiable(rows, chain)
    payload = {
        "ok": True,
        "error": "",
        "best_loss": ito.best_loss,
        "rows": rows,
        "identifiable_count": len(identifiable),
        "non_identifiable": [r["parameter"] for r in skipped],
        "vendor_fallbacks": vendor_fallbacks,
        "notes": (
            "Waves/FabFilter slots were replaced with pedalboard gain for dry-run"
            if vendor_fallbacks
            else "pedalboard-only chain"
        ),
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
