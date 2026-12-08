"""Optional third-party VST3 loading (Waves, FabFilter) via pedalboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mixing_plugin_decoder.config import (
    get_fabfilter_vst3_path,
    get_waves_vst3_path,
    load_env,
)


class VST3UnavailableError(RuntimeError):
    """Raised when a VST3 path is missing or the plugin cannot load."""


def resolve_vst3_path(
    vendor: str = "waves",
    explicit: str | Path | None = None,
) -> Path:
    """Resolve VST3 binary path from explicit arg or `.env` variables.

    Environment variables (documented in docs/SETUP.md):
      - WAVES_VST3_PATH
      - FABFILTER_VST3_PATH
    """
    load_env()
    if explicit is not None:
        path = Path(explicit)
    else:
        key = vendor.lower().strip()
        if key in {"waves", "wave"}:
            path = get_waves_vst3_path()
        elif key in {"fabfilter", "fab"}:
            path = get_fabfilter_vst3_path()
        else:
            raise ValueError(
                f"Unknown vendor {vendor!r}; use 'waves' or 'fabfilter', "
                "or pass an explicit path."
            )
        if path is None:
            env_name = (
                "WAVES_VST3_PATH"
                if key in {"waves", "wave"}
                else "FABFILTER_VST3_PATH"
            )
            raise VST3UnavailableError(
                f"{env_name} is not set. Create a local .env as described in "
                "docs/SETUP.md (do not commit .env)."
            )
    if not path.exists():
        raise VST3UnavailableError(f"VST3 path does not exist: {path}")
    return path


def load_vst3_plugin(
    vendor: str = "waves",
    explicit: str | Path | None = None,
) -> Any:
    """Load a VST3 plugin through pedalboard (optional; skipped in unit tests)."""
    try:
        from pedalboard import load_plugin
    except ImportError as exc:  # pragma: no cover
        raise VST3UnavailableError("pedalboard is required to load VST3") from exc

    path = resolve_vst3_path(vendor=vendor, explicit=explicit)
    try:
        return load_plugin(str(path))
    except Exception as exc:  # pragma: no cover - host/OS dependent
        raise VST3UnavailableError(f"Failed to load VST3 at {path}: {exc}") from exc
