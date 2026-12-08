#!/usr/bin/env python3
"""Determinism smoke: same seed → identical normalized params + audio digest.

Pattern inspired by VoxEffects `check_reproducibility.py`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixing_plugin_decoder.data.synthetic import make_synthetic_clip  # noqa: E402
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec  # noqa: E402


def _digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main() -> int:
    sr = 44100
    chain = PluginChain([PluginSpec(name="compressor"), PluginSpec(name="reverb")])
    rng_a = np.random.default_rng(0)
    rng_b = np.random.default_rng(0)
    dry = make_synthetic_clip(seconds=0.5, sample_rate=sr, kind="mix", seed=123)
    params_a = chain.sample_random_params(rng_a)
    params_b = chain.sample_random_params(rng_b)
    if params_a != params_b:
        print("FAIL: parameter sampling not reproducible under same seed", file=sys.stderr)
        return 1
    wet_a = chain.render(dry, sr, params_a)
    wet_b = chain.render(dry, sr, params_b)
    if _digest(wet_a) != _digest(wet_b):
        print("FAIL: renders diverge for identical inputs", file=sys.stderr)
        return 1
    # Second seed must differ (sanity: not a constant stub).
    other = chain.sample_random_params(np.random.default_rng(1))
    if other == params_a:
        print("FAIL: different seeds produced identical params", file=sys.stderr)
        return 1
    payload = {
        "ok": True,
        "param_digest": _digest(chain.normalize(params_a)),
        "audio_digest": _digest(wet_a),
        "shape": list(wet_a.shape),
    }
    out = ROOT / "outputs" / "reports" / "reproducibility.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print("check_reproducibility: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
