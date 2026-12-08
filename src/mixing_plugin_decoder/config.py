"""YAML config and environment loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Third-party VST3 paths (prefer Waves, then FabFilter). Never commit real values.
ENV_WAVES_VST3_PATH = "WAVES_VST3_PATH"
ENV_FABFILTER_VST3_PATH = "FABFILTER_VST3_PATH"
ENV_SAMPLE_RATE = "MPD_SAMPLE_RATE"
ENV_DATA_ROOT = "MPD_DATA_ROOT"
ENV_CHECKPOINT_ROOT = "MPD_CHECKPOINT_ROOT"
ENV_REPO_ROOT = "MPD_REPO_ROOT"


def load_env(dotenv_path: str | Path | None = None) -> None:
    """Load `.env` from cwd (or explicit path). Missing file is fine."""
    load_dotenv(dotenv_path=dotenv_path, override=False)


def get_waves_vst3_path() -> Path | None:
    raw = os.getenv(ENV_WAVES_VST3_PATH, "").strip()
    return Path(raw) if raw else None


def get_fabfilter_vst3_path() -> Path | None:
    raw = os.getenv(ENV_FABFILTER_VST3_PATH, "").strip()
    return Path(raw) if raw else None


def get_data_root(default: str | Path = "data") -> Path:
    return Path(os.getenv(ENV_DATA_ROOT, str(default)))


def get_checkpoint_root(default: str | Path = "checkpoints") -> Path:
    return Path(os.getenv(ENV_CHECKPOINT_ROOT, str(default)))


def get_repo_root(default: str | Path | None = None) -> Path | None:
    raw = os.getenv(ENV_REPO_ROOT, "").strip()
    if raw:
        return Path(raw)
    return Path(default) if default is not None else None


def get_sample_rate(default: int = 44100) -> int:
    raw = os.getenv(ENV_SAMPLE_RATE, "").strip()
    return int(raw) if raw else default


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data
