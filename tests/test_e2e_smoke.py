"""Smoke estimation path without downloading checkpoints."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "e2e_smoke.py"


def test_e2e_smoke_skip_tests(tmp_path: Path) -> None:
    out = tmp_path / "smoke_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--skip-tests",
            "--budget",
            "8",
            "--out-dir",
            str(out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = out / "e2e_smoke_result.json"
    assert result.is_file()
    payload = json.loads(result.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["ito"]["true_vs_estimated"]
    assert (out / "bridge_result.json").is_file()
    assert (out / "dry.wav").is_file()
