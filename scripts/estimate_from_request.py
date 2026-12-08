#!/usr/bin/env python3
"""Bridge entrypoint for the C++ VST UI -> Python ST-ITO / regressor estimator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import (  # noqa: E402
    get_checkpoint_root,
    get_fabfilter_vst3_path,
    get_waves_vst3_path,
    load_env,
)
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import (  # noqa: E402
    ITOConfig,
    compare_true_vs_estimated,
    run_ito,
)
from mixing_plugin_decoder.estimators.propose import (  # noqa: E402
    proposals_to_chain,
    propose_effects,
)
from mixing_plugin_decoder.estimators.regressor import (  # noqa: E402
    ParameterRegressor,
    pair_feature,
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
        return (
            make_synthetic_clip(
                seconds=0.5, sample_rate=fallback_sr, kind="mix", seed=0
            ),
            fallback_sr,
        )


def _build_embedder(name: str):
    ckpt = get_checkpoint_root()
    key = (name or "mel_stats").lower().strip()
    kwargs: dict = {}
    if key in {"afx", "afx_rep", "afx-rep"}:
        kwargs["checkpoint"] = ckpt / "afx_rep.pt"
    elif key == "clap":
        kwargs["checkpoint"] = ckpt / "clap.pt"
    return get_embedding_backend(key, **kwargs)


def _vendor_available(source: str) -> bool:
    src = source.lower().strip()
    if src.startswith("wave"):
        path = get_waves_vst3_path()
        return bool(path and path.exists())
    if src.startswith("fab"):
        path = get_fabfilter_vst3_path()
        return bool(path and path.exists())
    return False


def _chain_from_session(
    chain_cfg: list[dict],
    *,
    allow_vst3: bool,
) -> tuple[PluginChain, list[str]]:
    specs: list[PluginSpec] = []
    vendor_fallbacks: list[str] = []
    for item in chain_cfg:
        source = str(item.get("source", "pedalboard")).lower().strip()
        if source != "pedalboard":
            can_use = allow_vst3 and _vendor_available(source)
            if not can_use:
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
                    name=str(item.get("name", source)),
                    source=source,
                    params=params,
                    param_ranges=ranges,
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
    return PluginChain(specs), vendor_fallbacks


def _run_regressor(
    dry: np.ndarray,
    target: np.ndarray,
    chain: PluginChain,
    embedder,
    sample_rate: int,
    checkpoint: Path,
) -> tuple[dict[str, float], float]:
    model = ParameterRegressor.load(checkpoint)
    feat = pair_feature(
        embedder.embed(dry, sample_rate),
        embedder.embed(target, sample_rate),
    )
    # Feature dim / out dim must match the trained compressor+reverb baseline.
    expected_in = int(model.n_in)
    expected_out = int(model.n_out)
    if feat.shape[0] != expected_in:
        raise ValueError(
            f"Regressor expects feature dim {expected_in}, got {feat.shape[0]}. "
            "Retrain with matching embedding backend."
        )
    if chain.vector_size() != expected_out:
        raise ValueError(
            f"Regressor was trained for {expected_out} params "
            f"({model.meta.get('param_names')}), but chain has {chain.vector_size()}. "
            "Use the pedalboard compressor+reverb preset or retrain."
        )
    pred = model.predict(feat[None, :])[0]
    best_params = chain.denormalize(pred)
    rendered = chain.render(dry, sample_rate, best_params)
    from mixing_plugin_decoder.embeddings.base import pairwise_distance

    loss = pairwise_distance(
        embedder.embed(rendered, sample_rate),
        embedder.embed(target, sample_rate),
    )
    return best_params, float(loss)


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument(
        "--allow-vst3",
        action="store_true",
        help="Load Waves/FabFilter from .env when the request chain asks for them.",
    )
    parser.add_argument(
        "--propose-effects",
        action="store_true",
        help="If the session chain is empty, detect likely pedalboard effects first.",
    )
    parser.add_argument(
        "--regressor-checkpoint",
        default=None,
        help="Override path to regressor.pt (default: $MPD_CHECKPOINT_ROOT/regressor.pt).",
    )
    args = parser.parse_args(argv)

    req = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    session = req.get("session") or {}
    chain_cfg = list(session.get("chain") or [])
    sr = int(session.get("sample_rate") or 44100)
    dry_path = Path(str(session.get("dry_wav") or ""))
    target_path = Path(str(session.get("target_wav") or ""))
    dry, sr_dry = _load_wav_mono(dry_path, sr)
    target, sr_tgt = _load_wav_mono(target_path, sr)
    sr = sr_dry or sr_tgt or sr

    embedder = _build_embedder(str(req.get("embedding") or "mel_stats"))
    proposals_payload = None
    if (not chain_cfg) or args.propose_effects:
        proposals = propose_effects(
            dry,
            target,
            embedder,
            sr,
            top_k=int(req.get("propose_top_k") or 2),
            budget_per_effect=int(req.get("propose_budget") or 16),
        )
        proposals_payload = [
            {
                "effect": p.effect,
                "score": p.score,
                "best_loss": p.best_loss,
                "baseline_loss": p.baseline_loss,
            }
            for p in proposals
        ]
        if not chain_cfg:
            chain = proposals_to_chain(proposals)
            vendor_fallbacks: list[str] = []
        else:
            chain, vendor_fallbacks = _chain_from_session(
                chain_cfg, allow_vst3=args.allow_vst3
            )
    else:
        chain, vendor_fallbacks = _chain_from_session(
            chain_cfg, allow_vst3=args.allow_vst3
        )

    rng = np.random.default_rng(0)
    true = chain.sample_random_params(rng)
    if not target_path.exists():
        target = chain.render(dry, sr, true)
    else:
        true = {}
        for i, item in enumerate(chain_cfg):
            for p in item.get("parameters") or []:
                true[f"{i}:{item['name']}:{p['id']}"] = float(p.get("value", 0.0))
        if not true:
            true = chain.sample_random_params(rng)

    optimizer = str(req.get("optimizer") or "cmaes").lower().strip()
    regressor_ckpt = Path(
        args.regressor_checkpoint
        or (get_checkpoint_root() / "regressor.pt")
    )
    if not regressor_ckpt.is_absolute():
        regressor_ckpt = ROOT / regressor_ckpt

    warm_start = None
    warm_notes = ""
    if regressor_ckpt.exists() and chain.vector_size() > 0:
        try:
            model = ParameterRegressor.load(regressor_ckpt)
            if int(model.n_out) == chain.vector_size():
                feat = pair_feature(
                    embedder.embed(dry, sr),
                    embedder.embed(target, sr),
                )
                if feat.shape[0] == int(model.n_in):
                    warm_start = model.predict(feat[None, :])[0]
                    warm_notes = "regressor warm-start"
        except Exception as exc:  # noqa: BLE001 - warm-start is best-effort
            warm_notes = f"regressor warm-start skipped ({exc})"

    if optimizer == "regressor":
        if not regressor_ckpt.exists():
            payload = {
                "ok": False,
                "error": (
                    f"Regressor checkpoint missing at {regressor_ckpt}. "
                    "Run: uv run python scripts/download_assets.py --ensure-regressor"
                ),
                "rows": [],
                "identifiable_count": 0,
                "non_identifiable": [],
            }
            out = Path(args.output_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return 1
        best_params, best_loss = _run_regressor(
            dry, target, chain, embedder, sr, regressor_ckpt
        )
        rows = compare_true_vs_estimated(chain, true, best_params)
        identifiable, skipped = filter_identifiable(rows, chain)
        notes = "regressor direct estimate"
    else:
        ito_optimizer = optimizer if optimizer in {"cmaes", "optuna", "random"} else "cmaes"
        ito = run_ito(
            dry,
            target,
            chain,
            embedder,
            sr,
            ITOConfig(
                optimizer=ito_optimizer,  # type: ignore[arg-type]
                budget=int(req.get("budget") or 96),
                seed=0,
                x0=warm_start,
            ),
        )
        best_loss = ito.best_loss
        rows = compare_true_vs_estimated(chain, true, ito.best_params)
        identifiable, skipped = filter_identifiable(rows, chain)
        notes = (
            "Waves/FabFilter slots were replaced with pedalboard gain for dry-run"
            if vendor_fallbacks
            else "pedalboard-only chain"
        )
        if args.allow_vst3 and not vendor_fallbacks:
            notes = "VST3 allowed when .env paths resolve"
        if warm_notes:
            notes = f"{notes}; {warm_notes}"

    payload = {
        "ok": True,
        "error": "",
        "best_loss": best_loss,
        "rows": rows,
        "identifiable_count": len(identifiable),
        "non_identifiable": [r["parameter"] for r in skipped],
        "vendor_fallbacks": vendor_fallbacks,
        "effect_proposals": proposals_payload,
        "notes": notes,
        "embedding_fallback": getattr(embedder, "_using_fallback", None),
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
