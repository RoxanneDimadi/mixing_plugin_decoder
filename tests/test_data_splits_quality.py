"""Song-based splits and data-quality checks."""

from __future__ import annotations

import pandas as pd
import pytest

from mixing_plugin_decoder.data.quality import run_data_quality_checks
from mixing_plugin_decoder.data.splits import (
    assert_no_song_leakage,
    song_based_split,
)


def _frame() -> pd.DataFrame:
    rows = []
    for song in ["a", "b", "c", "d", "e"]:
        for i in range(3):
            rows.append(
                {
                    "song_id": song,
                    "clip_id": f"{song}_{i}",
                    "param::0:gain:gain_db": float(i) / 3.0,
                }
            )
    return pd.DataFrame(rows)


def test_song_based_split_no_leakage() -> None:
    train, test = song_based_split(_frame(), test_size=0.4, seed=0)
    assert_no_song_leakage(train, test)
    assert len(train) and len(test)
    assert set(train["song_id"]).isdisjoint(set(test["song_id"]))


def test_refuses_missing_song_column() -> None:
    with pytest.raises(KeyError):
        song_based_split(pd.DataFrame({"clip_id": [1]}))


def test_data_quality_detects_duplicates_and_missing() -> None:
    frame = _frame()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.loc[1, "clip_id"] = None
    report = run_data_quality_checks(
        frame, param_cols=["param::0:gain:gain_db"], required_cols=["song_id", "clip_id"]
    )
    assert report.n_duplicate_rows >= 1
    assert report.missing_by_column["clip_id"] >= 1
    assert report.warnings
