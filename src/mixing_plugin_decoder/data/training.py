"""Shared setup for training and evaluation, so both see the same splits."""

from __future__ import annotations

import os
from typing import Any

from mixing_plugin_decoder.config import get_data_root, load_yaml
from mixing_plugin_decoder.data.pairs import PairConfig
from mixing_plugin_decoder.data.pool import (
    SourceGroup,
    discover_groups,
    split_groups,
    synthetic_groups,
)
from mixing_plugin_decoder.plugins.chain import PluginChain, chain_from_config


def default_chain() -> PluginChain:
    """The VST's default preset, and the only chain the regressor covers."""
    plugins = {p["name"]: p for p in load_yaml("configs/plugins_pedalboard.yaml")["plugins"]}
    return chain_from_config([plugins["compressor"], plugins["reverb"]])


def load_splits(
    cfg: dict[str, Any], *, synthetic_only: bool = False
) -> dict[str, list[SourceGroup]]:
    data = cfg.get("data", {})
    seed = int(cfg.get("seed", 0))
    real: list[SourceGroup] = []
    if not synthetic_only:
        real = discover_groups(
            data.get("audio_dir"),
            get_data_root("data") if data.get("use_musdb", True) else None,
        )
    return split_groups(
        real + synthetic_groups(int(data.get("synthetic_groups", 200)), seed),
        val_size=float(data.get("val_size", 0.15)),
        test_size=float(data.get("test_size", 0.2)),
        family_test_size=data.get("family_test_size"),
        holdout_families=tuple(data.get("holdout_families") or ()),
        seed=seed,
    )


def pair_config(cfg: dict[str, Any]) -> PairConfig:
    data = cfg.get("data", {})
    return PairConfig(
        sample_rate=int(cfg.get("sample_rate", 44100)),
        clip_seconds=float(data.get("clip_seconds", 4.0)),
        warmup_seconds=float(data.get("warmup_seconds", 1.0)),
        seed=int(cfg.get("seed", 0)),
    )


def default_workers() -> int:
    return max(1, os.cpu_count() or 1)
