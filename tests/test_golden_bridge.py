"""Golden request shape → estimate_from_request (bridge contract)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "request_min.json"


def test_golden_request_runs() -> None:
    out = ROOT / "outputs" / "golden_bridge_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "estimate_from_request.py"),
            "--request-json",
            str(GOLDEN),
            "--output-json",
            str(out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert "rows" in payload
    assert isinstance(payload["rows"], list)
    assert payload["rows"], "expected at least one parameter row"
    for key in ("parameter", "true_norm", "estimated_norm", "abs_error"):
        assert key in payload["rows"][0]
