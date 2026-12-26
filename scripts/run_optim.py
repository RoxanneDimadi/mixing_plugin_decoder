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

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.config import get_checkpoint_root, load_env  # noqa: E402
from mixing_plugin_decoder.data.training import default_chain  # noqa: E402
from mixing_plugin_decoder.embeddings.base import get_embedding_backend  # noqa: E402
from mixing_plugin_decoder.estimators.ito import ITOConfig, run_ito  # noqa: E402
from mixing_plugin_decoder.estimators.objective import SpectralMatch  # noqa: E402
from mixing_plugin_decoder.estimators.recording_pair import (  # noqa: E402
    load_stereo,
    prepare_pair,
)
from mixing_plugin_decoder.estimators.warmstart import (  # noqa: E402
    load_for_chain,
    predict_params,
)


def main(argv: list[str] | None = None) -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Dry / input WAV")
    parser.add_argument("--target", required=True, help="Target / reference WAV")
    parser.add_argument("--algorithm", default="cmaes", choices=["cmaes", "optuna", "random", "regressor"])
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--embedding", default="mel_stats", choices=["mel_stats", "afx_rep", "clap"])
    parser.add_argument("--out-dir", default="outputs/ito/run_optim")
    parser.add_argument("--warm-start-regressor", action="store_true", default=True)
    parser.add_argument("--no-warm-start-regressor", action="store_false", dest="warm_start_regressor")
    args = parser.parse_args(argv)

    dry_path = Path(args.input)
    target_path = Path(args.target)
    sr = 44100
    full_dry = load_stereo(dry_path, sr)
    pair = prepare_pair(full_dry, load_stereo(target_path, sr), sr)
    if not pair.aligned:
        print(
            "warning: the target does not follow the dry recording; matching overall "
            "sound only, so settings are a rough guess",
            file=sys.stderr,
        )

    chain = default_chain()
    ckpt_root = get_checkpoint_root()
    emb_kwargs = {}
    if args.embedding == "afx_rep":
        emb_kwargs["checkpoint"] = ckpt_root / "afx_rep.pt"
    elif args.embedding == "clap":
        emb_kwargs["checkpoint"] = ckpt_root / "clap.pt"
    embedder = get_embedding_backend(args.embedding, **emb_kwargs)

    predicted = None
    reg_path = Path(ckpt_root) / "regressor.pt"
    if not reg_path.is_absolute():
        reg_path = ROOT / reg_path
    wants_regressor = args.algorithm == "regressor" or args.warm_start_regressor
    if wants_regressor and reg_path.exists() and pair.aligned:
        model = load_for_chain(reg_path, chain)
        predicted = predict_params(model, chain, pair.dry, pair.target, sr, pair.warmup)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.algorithm == "regressor":
        if predicted is None:
            raise SystemExit(
                "regressor needs an aligned target and a checkpoint "
                "(download_assets --ensure-regressor)"
            )
        best_params = predicted
        rendered = chain.render(full_dry, sr, best_params)
        history = []
        best_loss = SpectralMatch(pair.target, warmup=pair.warmup).distance(
            chain.render(pair.dry, sr, best_params)
        )
        optimizer = "regressor"
        warm = False
    else:
        result = run_ito(
            pair.dry,
            pair.target,
            chain,
            embedder,
            sr,
            ITOConfig(
                optimizer=args.algorithm,  # type: ignore[arg-type]
                budget=args.budget,
                seed=0,
                x0=None if predicted is None else chain.normalize(predicted),
                objective="spectral" if pair.aligned else "embedding",
                warmup=pair.warmup,
            ),
        )
        best_params = result.best_params
        rendered = chain.render(full_dry, sr, best_params)
        history = result.history
        best_loss = result.best_loss
        optimizer = result.optimizer
        warm = result.warm_started

    sf.write(str(out_dir / "output.wav"), rendered.T, sr)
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
