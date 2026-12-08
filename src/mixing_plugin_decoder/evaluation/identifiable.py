"""Mark parameters that cannot be identified from audio (not failures)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from mixing_plugin_decoder.plugins.chain import PluginChain


def filter_identifiable(
    rows: list[dict[str, Any]],
    chain: PluginChain | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into identifiable vs non-identifiable parameter errors."""
    non_id = set(chain.non_identifiable_params()) if chain is not None else set()
    identifiable: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in rows:
        name = str(row.get("parameter", ""))
        flagged = bool(row.get("non_identifiable")) or name in non_id
        if flagged:
            skipped.append({**row, "non_identifiable": True})
        else:
            identifiable.append({**row, "non_identifiable": False})
    return identifiable, skipped


def annotate_frame(frame: pd.DataFrame, chain: PluginChain) -> pd.DataFrame:
    out = frame.copy()
    non_id = set(chain.non_identifiable_params())
    if "parameter" in out.columns:
        out["non_identifiable"] = out["parameter"].astype(str).isin(non_id)
    return out
