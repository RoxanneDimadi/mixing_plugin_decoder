"""Seeded render determinism (VoxEffects-style)."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

from mixing_plugin_decoder.data.synthetic import make_synthetic_clip
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec

ROOT = Path(__file__).resolve().parents[1]


def test_same_seed_same_audio_digest() -> None:
    chain = PluginChain([PluginSpec(name="compressor")])
    dry = make_synthetic_clip(seconds=0.3, kind="mix", seed=9)
    p1 = chain.sample_random_params(np.random.default_rng(3))
    p2 = chain.sample_random_params(np.random.default_rng(3))
    assert p1 == p2
    a = chain.render(dry, 44100, p1)
    b = chain.render(dry, 44100, p2)
    da = hashlib.sha256(a.tobytes()).hexdigest()
    db = hashlib.sha256(b.tobytes()).hexdigest()
    assert da == db


def test_check_reproducibility_script() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_reproducibility.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "check_reproducibility: ok" in proc.stdout
