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
    load_yaml,
)
from mixing_plugin_decoder.data.strip import strip_from_config  # noqa: E402
from mixing_plugin_decoder.data.synthetic import make_music_clip  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import (  # noqa: E402
    ITOConfig,
    compare_true_vs_estimated,
    run_ito,
)
from mixing_plugin_decoder.estimators.objective import SpectralMatch  # noqa: E402
from mixing_plugin_decoder.estimators.propose import (  # noqa: E402
    proposals_to_chain,
    propose_effects,
)
from mixing_plugin_decoder.estimators.recording_pair import (  # noqa: E402
    MODEL_SAMPLE_RATE,
    RecordingPair,
    load_stereo,
    prepare_pair,
)
from mixing_plugin_decoder.estimators.strip import (  # noqa: E402
    StripSearch,
    estimate_strip,
)
from mixing_plugin_decoder.estimators.strip_model import StripModel  # noqa: E402
from mixing_plugin_decoder.estimators.warmstart import (  # noqa: E402
    load_for_chain,
    predict_params,
)
from mixing_plugin_decoder.evaluation.identifiable import filter_identifiable  # noqa: E402
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec  # noqa: E402
from mixing_plugin_decoder.plugins.labels import (  # noqa: E402
    effect_label,
    format_value,
    param_label,
)


def _load_wav(path: Path | None) -> np.ndarray:
    """Stereo audio at the model's rate; a synthetic clip when no file was chosen."""
    if path is None:
        return make_music_clip(0, 0, seconds=5.0, sample_rate=MODEL_SAMPLE_RATE)
    return load_stereo(path)


def _fail(output_json: str, message: str) -> int:
    payload = {
        "ok": False,
        "error": message,
        "rows": [],
        "identifiable_count": 0,
        "non_identifiable": [],
    }
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(message, file=sys.stderr)
    return 1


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


def _add_labels(rows: list[dict], params: dict[str, float]) -> list[dict]:
    for row in rows:
        _, effect, key = row["parameter"].split(":", 2)
        row["label"] = param_label(effect, key)
        row["display"] = format_value(key, params[row["parameter"]])
    return rows


def _detect(pair: RecordingPair, req: dict, checkpoint: Path) -> dict:
    """Find the effects as well as their settings; the user named no chain."""
    strip = strip_from_config(load_yaml(ROOT / "configs" / "strip.yaml"))
    model = StripModel.load(checkpoint, strip)
    direct = str(req.get("optimizer") or "").lower() == "regressor"
    found = estimate_strip(
        pair.dry,
        pair.target,
        strip,
        model,
        pair.sample_rate,
        pair.warmup,
        StripSearch(budget=0 if direct else int(req.get("budget") or 800)),
    )
    chain, params = found.as_chain(strip)
    skipped = set(chain.fixed_params())
    normal = dict(zip(chain.param_names(), chain.normalize(params), strict=True))
    rows = [
        {
            "parameter": name,
            "estimated_norm": float(normal[name]),
            "non_identifiable": False,
            "has_reference": False,
        }
        for name in chain.param_names()
        if name not in skipped
    ]
    names = [p.name for p in chain.plugins]
    notes = ["effects detected from the audio"]
    if pair.lag:
        notes.append(f"target shifted by {pair.lag} samples to line up with dry")
    if not pair.stereo_target and "reverb" in names:
        notes.append("mono target: reverb width and wet level cannot be told apart")
    return {
        "ok": True,
        "error": "",
        "best_loss": found.loss,
        "untouched_loss": found.untouched_loss,
        "summary": "Found: " + ", ".join(effect_label(n) for n in names)
        if names
        else "No effects found",
        "rows": _add_labels(rows, params),
        "identifiable_count": len(rows),
        "non_identifiable": [],
        "vendor_fallbacks": [],
        "effect_proposals": [
            {
                "effect": name,
                "score": chance,
                "used": i in found.active,
            }
            for i, (name, chance) in enumerate(found.probability.items())
        ],
        "truth_known": False,
        "aligned": True,
        "notes": "; ".join(notes),
        "embedding_fallback": None,
    }


def _write(output_json: str, payload: dict) -> int:
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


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
    parser.add_argument(
        "--detector-checkpoint",
        default=None,
        help="Override path to detector.pt, used when the request names no chain.",
    )
    args = parser.parse_args(argv)

    req = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    session = req.get("session") or {}
    chain_cfg = list(session.get("chain") or [])
    paths: dict[str, Path | None] = {}
    for key in ("dry_wav", "target_wav"):
        raw = str(session.get(key) or "").strip()
        paths[key] = Path(raw) if raw else None
        # An unreadable path must stop here: estimating on stand-in audio would return
        # settings that have nothing to do with the user's recording.
        if raw and not Path(raw).is_file():
            return _fail(args.output_json, f"{key} not found: {raw}")
    sr = MODEL_SAMPLE_RATE
    try:
        dry = _load_wav(paths["dry_wav"])
        target = _load_wav(paths["target_wav"]) if paths["target_wav"] else None
    except Exception as exc:  # noqa: BLE001 - report any decoder error to the UI
        return _fail(args.output_json, f"could not read audio: {exc}")
    if min(x.shape[-1] for x in (dry, target) if x is not None) < 1024:
        return _fail(args.output_json, "audio is too short to analyse")

    detector_problem = ""
    if target is not None and not chain_cfg:
        detector = Path(
            args.detector_checkpoint or get_checkpoint_root() / "detector.pt"
        )
        detector = detector if detector.is_absolute() else ROOT / detector
        whole = prepare_pair(dry, target, sr)
        if not whole.aligned:
            detector_problem = "the target does not follow the dry recording"
        elif not detector.exists():
            detector_problem = (
                f"no detector at {detector}; run: "
                "uv run python scripts/train_detector.py"
            )
        else:
            try:
                return _write(args.output_json, _detect(whole, req, detector))
            except ValueError as exc:  # checkpoint from another version
                detector_problem = str(exc)

    embedder = _build_embedder(str(req.get("embedding") or "mel_stats"))
    proposals_payload = None
    if target is None and not chain_cfg:
        chain, vendor_fallbacks = _chain_from_session([], allow_vst3=False)
    elif (not chain_cfg) or args.propose_effects:
        proposals = propose_effects(
            dry,
            target if target is not None else dry,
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

    # Only a demo run (no target file) knows the real settings. Otherwise the reference
    # column holds the knob positions the plugin sent, which are not the answer.
    truth_known = target is None
    if target is None:
        reference = chain.sample_random_params(np.random.default_rng(0), dry)
        target = chain.render(dry, sr, reference)
    else:
        reference = {}
        for name in chain.param_names():
            index, _, key = name.split(":", 2)
            sent = chain.plugins[int(index)].params
            lo, hi = chain.plugins[int(index)].resolved_ranges()[key]
            reference[name] = float(sent.get(key, (lo + hi) / 2))

    pair = prepare_pair(dry, target, sr)
    notes: list[str] = []
    if detector_problem:
        notes.append(f"rough effect guess only ({detector_problem})")
    optimizer = str(req.get("optimizer") or "cmaes").lower().strip()
    regressor_ckpt = Path(
        args.regressor_checkpoint
        or (get_checkpoint_root() / "regressor.pt")
    )
    if not regressor_ckpt.is_absolute():
        regressor_ckpt = ROOT / regressor_ckpt

    predicted = None
    problem = ""
    if not pair.aligned:
        problem = "the target does not follow the dry recording"
    elif not regressor_ckpt.exists():
        problem = (
            f"no checkpoint at {regressor_ckpt}; run: "
            "uv run python scripts/download_assets.py --ensure-regressor"
        )
    else:
        try:
            model = load_for_chain(regressor_ckpt, chain)
            predicted = predict_params(
                model, chain, pair.dry, pair.target, sr, pair.warmup
            )
        except Exception as exc:  # noqa: BLE001 - the search can run without it
            problem = str(exc)

    if optimizer == "regressor":
        if predicted is None:
            return _fail(args.output_json, f"regressor unavailable: {problem}")
        best_params = predicted
        rendered = chain.render(pair.dry, sr, best_params)
        best_loss = SpectralMatch(pair.target, warmup=pair.warmup).distance(rendered)
        notes.append("regressor direct estimate")
    else:
        known = {"cmaes", "optuna", "random"}
        ito = run_ito(
            pair.dry,
            pair.target,
            chain,
            embedder,
            sr,
            ITOConfig(
                optimizer=optimizer if optimizer in known else "cmaes",  # type: ignore[arg-type]
                budget=int(req.get("budget") or 300),
                seed=0,
                x0=None if predicted is None else chain.normalize(predicted),
                objective="spectral" if pair.aligned else "embedding",
                warmup=pair.warmup,
            ),
        )
        best_params, best_loss = ito.best_params, ito.best_loss
        if predicted is not None:
            notes.append("regressor warm-start")
        elif chain.free_param_names():
            notes.append(f"no regressor warm-start ({problem})")

    rows = compare_true_vs_estimated(chain, reference, best_params)
    identifiable, skipped = filter_identifiable(rows, chain)
    if vendor_fallbacks:
        notes.append(
            "Waves/FabFilter slots were replaced with pedalboard gain for dry-run"
        )
    if pair.aligned and pair.lag:
        notes.append(f"target shifted by {pair.lag} samples to line up with dry")
    if not pair.aligned:
        notes.append("matched overall sound only, so settings are a rough guess")
    if not pair.stereo_target and any(n.endswith(":width") for n in reference):
        notes.append("mono target: reverb width and wet level cannot be told apart")
    if not truth_known:
        notes.append("reference column shows current knob positions, not true settings")

    payload = {
        "ok": True,
        "error": "",
        "best_loss": best_loss,
        "rows": _add_labels(rows, {**reference, **best_params}),
        "identifiable_count": len(identifiable),
        "non_identifiable": [r["parameter"] for r in skipped],
        "vendor_fallbacks": vendor_fallbacks,
        "effect_proposals": proposals_payload,
        "truth_known": truth_known,
        "aligned": pair.aligned,
        "notes": "; ".join(notes),
        "embedding_fallback": getattr(embedder, "_using_fallback", None),
    }
    return _write(args.output_json, payload)


if __name__ == "__main__":
    raise SystemExit(main())
