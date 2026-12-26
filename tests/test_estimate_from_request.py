"""Tests for scripts/estimate_from_request.py using temp JSON + synthetic audio."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "estimate_from_request.py"


def _write_silent_wav(path: Path, sr: int = 44100, seconds: float = 0.25) -> None:
    import soundfile as sf

    n = int(sr * seconds)
    audio = (np.random.default_rng(0).standard_normal(n) * 0.01).astype(np.float32)
    sf.write(str(path), audio, sr)


def _run_bridge(tmp_path: Path, request: dict, *extra: str) -> dict:
    req_path = tmp_path / "request.json"
    out_path = tmp_path / "result.json"
    req_path.write_text(json.dumps(request), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--request-json",
            str(req_path),
            "--output-json",
            str(out_path),
            *extra,
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out_path.exists()
    return json.loads(out_path.read_text(encoding="utf-8"))


def test_estimate_from_request_pedalboard_chain(tmp_path: Path) -> None:
    dry = tmp_path / "dry.wav"
    target = tmp_path / "target.wav"
    _write_silent_wav(dry)
    _write_silent_wav(target)

    payload = _run_bridge(
        tmp_path,
        {
            "optimizer": "random",
            "budget": 8,
            "embedding": "mel_stats",
            "session": {
                "song_id": "pytest",
                "sample_rate": 44100,
                "dry_wav": str(dry),
                "target_wav": str(target),
                "chain": [
                    {
                        "name": "gain",
                        "source": "pedalboard",
                        "parameters": [
                            {
                                "id": "gain_db",
                                "min": -24.0,
                                "max": 24.0,
                                "value": 0.0,
                            }
                        ],
                    }
                ],
            },
        },
    )
    assert payload["ok"] is True
    assert "rows" in payload
    assert payload["best_loss"] >= 0.0


def test_estimate_from_request_empty_chain_gets_defaults(tmp_path: Path) -> None:
    payload = _run_bridge(
        tmp_path,
        {
            "optimizer": "random",
            "budget": 4,
            "embedding": "mel_stats",
            "session": {
                "song_id": "empty",
                "sample_rate": 44100,
                "dry_wav": "",
                "target_wav": "",
                "chain": [],
            },
        },
    )
    assert payload["ok"] is True
    assert len(payload["rows"]) >= 1


def test_estimate_from_request_vendor_source_falls_back(tmp_path: Path) -> None:
    payload = _run_bridge(
        tmp_path,
        {
            "optimizer": "random",
            "budget": 4,
            "embedding": "mel_stats",
            "session": {
                "song_id": "waves-proxy",
                "sample_rate": 44100,
                "dry_wav": "",
                "target_wav": "",
                "chain": [
                    {
                        "name": "waves_plugin",
                        "source": "waves",
                        "vst3_path": "C:\\missing\\plugin.vst3",
                        "parameters": [],
                    }
                ],
            },
        },
    )
    assert payload["ok"] is True
    assert payload.get("vendor_fallbacks")
    assert "pedalboard" in payload.get("notes", "").lower() or "gain" in payload.get(
        "notes", ""
    ).lower()


def test_estimate_from_request_regressor_optimizer(tmp_path: Path) -> None:
    ckpt = tmp_path / "regressor.pt"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train_regressor.py"),
            "--synthetic-only",
            "--examples",
            "100",
            "--epochs",
            "3",
            "--checkpoint",
            str(ckpt),
        ],
        cwd=str(ROOT),
        check=True,
    )
    dry = tmp_path / "dry.wav"
    target = tmp_path / "target.wav"
    _write_silent_wav(dry)
    _write_silent_wav(target)
    payload = _run_bridge(
        tmp_path,
        {
            "optimizer": "regressor",
            "embedding": "mel_stats",
            "session": {
                "song_id": "regressor",
                "sample_rate": 44100,
                "dry_wav": str(dry),
                "target_wav": str(target),
                "chain": [
                    {
                        "name": "compressor",
                        "source": "pedalboard",
                        "parameters": [
                            {
                                "id": "threshold_db",
                                "min": -40.0,
                                "max": 0.0,
                                "value": -18.0,
                            },
                            {"id": "ratio", "min": 1.0, "max": 20.0, "value": 4.0},
                            {
                                "id": "attack_ms",
                                "min": 0.1,
                                "max": 100.0,
                                "value": 10.0,
                            },
                            {
                                "id": "release_ms",
                                "min": 10.0,
                                "max": 500.0,
                                "value": 100.0,
                            },
                        ],
                    },
                    {
                        "name": "reverb",
                        "source": "pedalboard",
                        "parameters": [
                            {"id": "room_size", "min": 0.0, "max": 1.0, "value": 0.4},
                            {"id": "damping", "min": 0.0, "max": 1.0, "value": 0.5},
                            {"id": "wet_level", "min": 0.0, "max": 1.0, "value": 0.3},
                            {"id": "dry_level", "min": 0.0, "max": 1.0, "value": 0.7},
                            {"id": "width", "min": 0.0, "max": 1.0, "value": 1.0},
                            {"id": "freeze_mode", "min": 0.0, "max": 1.0, "value": 0.0},
                        ],
                    },
                ],
            },
        },
        "--regressor-checkpoint",
        str(ckpt),
    )
    assert payload["ok"] is True
    assert "regressor" in payload.get("notes", "").lower()
    assert len(payload["rows"]) == 10


def test_estimate_from_request_windows_unicode_path_in_json(tmp_path: Path) -> None:
    nested = tmp_path / "Users" / "José" / "音楽"
    nested.mkdir(parents=True)
    dry = nested / "dry.wav"
    _write_silent_wav(dry)
    payload = _run_bridge(
        tmp_path,
        {
            "optimizer": "random",
            "budget": 4,
            "embedding": "mel_stats",
            "session": {
                "song_id": "unicode",
                "sample_rate": 44100,
                "dry_wav": str(dry),
                "target_wav": "",
                "chain": [
                    {
                        "name": "gain",
                        "source": "pedalboard",
                        "parameters": [
                            {"id": "gain_db", "min": -24.0, "max": 24.0, "value": 3.0}
                        ],
                    }
                ],
            },
        },
    )
    assert payload["ok"] is True


def test_missing_file_is_an_error_not_stand_in_audio(tmp_path: Path) -> None:
    req, out = tmp_path / "request.json", tmp_path / "result.json"
    session = {"dry_wav": str(tmp_path / "nope.wav"), "target_wav": "", "chain": []}
    req.write_text(json.dumps({"session": session}), encoding="utf-8")
    cmd = [sys.executable, str(SCRIPT), "--request-json", str(req)]
    proc = subprocess.run([*cmd, "--output-json", str(out)], check=False)
    assert proc.returncode == 1
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is False and "not found" in payload["error"]


def test_knob_positions_are_not_reported_as_truth(tmp_path: Path) -> None:
    dry = tmp_path / "dry.wav"
    _write_silent_wav(dry)
    gain = {"id": "gain_db", "min": -24.0, "max": 24.0, "value": 3.0}
    request = {
        "optimizer": "random",
        "budget": 4,
        "session": {
            "dry_wav": str(dry),
            "target_wav": str(dry),
            "chain": [{"name": "gain", "source": "pedalboard", "parameters": [gain]}],
        },
    }
    payload = _run_bridge(tmp_path, request)
    assert payload["truth_known"] is False
    assert "knob positions" in payload["notes"]
