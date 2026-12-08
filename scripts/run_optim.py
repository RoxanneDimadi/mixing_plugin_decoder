#!/usr/bin/env python3
"""ST-ITO-style CLI: optimize plugin params so dry matches a target WAV.

Mirrors csteinmetz1/st-ito `scripts/run_optim.py` entrypoint shape while using
this repo's PluginChain + ITO / regressor stack.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, load_env  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import ITOConfig, run_ito  # noqa: E402
from mixing_plugin_decoder.estimators.regressor import (  # noqa: E402
    ParameterRegressor,
    pair_feature,
)
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec  # noqa: E402


def _load_mono(path: Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if target_sr is not None and sr != target_sr:
        import torch
        import torchaudio

        wav = torch.from_numpy(audio).unsqueeze(0)
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        audio = wav.squeeze(0).cpu().numpy().astype(np.float32)
        sr = target_sr
    return audio, int(sr)


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Dry / input WAV")
    parser.add_argument("--target", required=True, help="Target / reference WAV")
    parser.add_argument("--algorithm", default="cmaes", choices=["cmaes", "optuna", "random", "regressor"])
    parser.add_argument("--budget", type=int, default=96)
    parser.add_argument("--embedding", default="mel_stats", choices=["mel_stats", "afx_rep", "clap"])
    parser.add_argument("--out-dir", default="outputs/ito/run_optim")
    parser.add_argument("--warm-start-regressor", action="store_true", default=True)
    parser.add_argument("--no-warm-start-regressor", action="store_false", dest="warm_start_regressor")
    args = parser.parse_args(argv)

    dry_path = Path(args.input)
    target_path = Path(args.target)
    dry, sr = _load_mono(dry_path)
    target, _ = _load_mono(target_path, target_sr=sr)
    n = min(len(dry), len(target))
    dry, target = dry[:n], target[:n]

    chain = PluginChain([PluginSpec(name="compressor"), PluginSpec(name="reverb")])
    ckpt_root = get_checkpoint_root()
    emb_kwargs = {}
    if args.embedding == "afx_rep":
        emb_kwargs["checkpoint"] = ckpt_root / "afx_rep.pt"
    elif args.embedding == "clap":
        emb_kwargs["checkpoint"] = ckpt_root / "clap.pt"
    embedder = get_embedding_backend(args.embedding, **emb_kwargs)

    x0 = None
    reg_path = Path(ckpt_root) / "regressor.pt"
    if not reg_path.is_absolute():
        reg_path = ROOT / reg_path
    if args.warm_start_regressor and reg_path.exists() and args.algorithm != "regressor":
        model = ParameterRegressor.load(reg_path)
        feat = pair_feature(embedder.embed(dry, sr), embedder.embed(target, sr))
        if feat.shape[0] == model.n_in and chain.vector_size() == model.n_out:
            x0 = model.predict(feat[None, :])[0]

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.algorithm == "regressor":
        if not reg_path.exists():
            raise SystemExit("regressor checkpoint missing; run download_assets --ensure-regressor")
        model = ParameterRegressor.load(reg_path)
        feat = pair_feature(embedder.embed(dry, sr), embedder.embed(target, sr))
        vec = model.predict(feat[None, :])[0]
        best_params = chain.denormalize(vec)
        rendered = chain.render(dry, sr, best_params)
        history = []
        best_loss = float("nan")
        optimizer = "regressor"
        warm = False
    else:
        result = run_ito(
            dry,
            target,
            chain,
            embedder,
            sr,
            ITOConfig(
                optimizer=args.algorithm,  # type: ignore[arg-type]
                budget=args.budget,
                seed=0,
                x0=x0,
            ),
        )
        best_params = result.best_params
        rendered = chain.render(dry, sr, best_params)
        history = result.history
        best_loss = result.best_loss
        optimizer = result.optimizer
        warm = result.warm_started

    sf.write(str(out_dir / "output.wav"), rendered, sr)
    payload = {
        "input": str(dry_path),
        "target": str(target_path),
        "algorithm": optimizer,
        "budget": args.budget,
        "embedding": args.embedding,
        "warm_started": warm,
        "best_loss": best_loss,
        "best_params": best_params,
        "history": history,
    }
    (out_dir / "params.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history), encoding="utf-8")
    print(json.dumps({"ok": True, "out_dir": str(out_dir), "best_loss": best_loss}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
