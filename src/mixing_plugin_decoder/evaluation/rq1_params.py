"""RQ1: parameter recovery accuracy (normalized MAE + bootstrap CIs)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def param_mae_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            columns=["parameter", "mae", "n", "non_identifiable"]
        )
    if "non_identifiable" not in frame.columns:
        usable = frame.copy()
        usable["non_identifiable"] = False
    else:
        usable = frame.loc[~frame["non_identifiable"].astype(bool)].copy()
    if usable.empty:
        return pd.DataFrame(columns=["parameter", "mae", "n", "non_identifiable"])
    grouped = (
        usable.groupby("parameter", as_index=False)
        .agg(mae=("abs_error", "mean"), n=("abs_error", "count"))
        .sort_values("parameter")
    )
    grouped["non_identifiable"] = False
    return grouped.reset_index(drop=True)


def bootstrap_mae(
    errors: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap mean absolute error with percentile CI."""
    errors = np.asarray(errors, dtype=np.float64).ravel()
    if errors.size == 0:
        return {"mae": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(errors, size=errors.size, replace=True)
        means.append(float(np.mean(sample)))
    means_arr = np.sort(np.asarray(means))
    lo = float(np.quantile(means_arr, alpha / 2))
    hi = float(np.quantile(means_arr, 1 - alpha / 2))
    return {"mae": float(np.mean(errors)), "ci_low": lo, "ci_high": hi}
