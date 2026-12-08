"""Download inventory helpers (no network downloads in unit tests)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_assets.py"


def test_inventory_exits_zero_and_lists_afx() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--inventory"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "afx_rep" in proc.stdout
    assert "musdb18hq" in proc.stdout
    assert "30" in proc.stdout


def test_inventory_json_under_limit_for_smoke() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--inventory", "--smoke", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["under_limit"] is True
    assert payload["total_bytes"] < 30 * 1024**3
    keys = {a["key"] for a in payload["assets"]}
    assert keys == {"afx_rep"}


def test_docs_mention_size_gate() -> None:
    text = (ROOT / "docs" / "DATA_DOWNLOADS.md").read_text(encoding="utf-8")
    assert "30 GB" in text
    assert "download_assets.py" in text
    assert "e2e-smoke" in text or "e2e_smoke" in text
    assert "ensure-regressor" in text
    assert "regressor" in text


def test_inventory_lists_regressor() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--inventory", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    keys = {a["key"] for a in payload["assets"]}
    assert "regressor" in keys
    assert "afx_rep" in keys
