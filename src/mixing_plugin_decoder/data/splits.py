"""Song-based train/test splits (never plain random row splits)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def song_based_split(
    frame: pd.DataFrame,
    song_col: str = "song_id",
    test_size: float = 0.2,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split so no song appears in both train and test.

    Raises if `song_col` is missing or there are fewer than two songs.
    """
    if song_col not in frame.columns:
        raise KeyError(f"Missing song column {song_col!r}; refusing random split.")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")

    songs = sorted(frame[song_col].astype(str).unique().tolist())
    if len(songs) < 2:
        raise ValueError("Need at least two songs for a song-based split.")

    rng = np.random.default_rng(seed)
    songs_arr = np.asarray(songs, dtype=object)
    rng.shuffle(songs_arr)
    n_test = max(1, int(round(len(songs_arr) * test_size)))
    n_test = min(n_test, len(songs_arr) - 1)
    test_songs = set(songs_arr[:n_test].tolist())
    train_songs = set(songs_arr[n_test:].tolist())

    train = frame[frame[song_col].astype(str).isin(train_songs)].copy()
    test = frame[frame[song_col].astype(str).isin(test_songs)].copy()
    assert train_songs.isdisjoint(test_songs)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def assert_no_song_leakage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    song_col: str = "song_id",
) -> None:
    train_songs = set(train[song_col].astype(str))
    test_songs = set(test[song_col].astype(str))
    overlap = train_songs & test_songs
    if overlap:
        raise AssertionError(f"Song leakage detected: {sorted(overlap)[:10]}")


def group_counts(frame: pd.DataFrame, song_col: str = "song_id") -> dict[str, int]:
    return frame[song_col].astype(str).value_counts().to_dict()


def validate_song_ids(song_ids: Sequence[str]) -> None:
    if len(song_ids) != len(set(song_ids)):
        raise ValueError("Duplicate song ids in listing.")
