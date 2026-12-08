"""Data-quality checks: duplicates, missing values, dtypes, imbalance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DataQualityReport:
    n_rows: int
    n_duplicate_rows: int
    missing_by_column: dict[str, int]
    dtype_by_column: dict[str, str]
    param_range_imbalance: dict[str, dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_duplicate_rows == 0 and not any(
            v > 0 for v in self.missing_by_column.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_duplicate_rows": self.n_duplicate_rows,
            "missing_by_column": self.missing_by_column,
            "dtype_by_column": self.dtype_by_column,
            "param_range_imbalance": self.param_range_imbalance,
            "warnings": self.warnings,
            "ok": self.ok,
        }


def _param_imbalance(
    frame: pd.DataFrame,
    param_cols: list[str],
    edge: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Fraction of values near 0 or 1 for normalized parameters."""
    out: dict[str, dict[str, float]] = {}
    for col in param_cols:
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="coerce").dropna().to_numpy()
        if values.size == 0:
            continue
        near_low = float(np.mean(values <= edge))
        near_high = float(np.mean(values >= 1.0 - edge))
        out[col] = {
            "near_low": near_low,
            "near_high": near_high,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
    return out


def run_data_quality_checks(
    frame: pd.DataFrame,
    param_cols: list[str] | None = None,
    required_cols: list[str] | None = None,
    song_col: str = "song_id",
) -> DataQualityReport:
    """Check duplicates, missing values, dtypes, and parameter-range imbalance."""
    required = required_cols or ["song_id", "clip_id"]
    warnings: list[str] = []

    missing = {c: int(frame[c].isna().sum()) for c in frame.columns}
    for col in required:
        if col not in frame.columns:
            warnings.append(f"missing required column: {col}")
        elif missing.get(col, 0) > 0:
            warnings.append(f"nulls in required column: {col}")

    dup = int(frame.duplicated().sum())
    if dup:
        warnings.append(f"found {dup} duplicate rows")

    if song_col in frame.columns:
        n_songs = frame[song_col].nunique(dropna=True)
        if n_songs < 2:
            warnings.append("fewer than two songs; cannot form a leakage-free split")

    param_cols = param_cols or [
        c for c in frame.columns if c.startswith("param_") or ":" in c
    ]
    imbalance = _param_imbalance(frame, param_cols)
    for col, stats in imbalance.items():
        if stats["near_low"] > 0.8 or stats["near_high"] > 0.8:
            warnings.append(
                f"parameter imbalance on {col}: "
                f"near_low={stats['near_low']:.2f}, near_high={stats['near_high']:.2f}"
            )
        if stats["std"] < 1e-3:
            warnings.append(f"near-constant parameter column: {col}")

    dtypes = {c: str(frame[c].dtype) for c in frame.columns}
    return DataQualityReport(
        n_rows=len(frame),
        n_duplicate_rows=dup,
        missing_by_column=missing,
        dtype_by_column=dtypes,
        param_range_imbalance=imbalance,
        warnings=warnings,
    )
