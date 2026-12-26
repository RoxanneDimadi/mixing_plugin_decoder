"""Use a trained regressor for a chain, matching parameters by name."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.paired import FEATURE_VERSION, paired_features
from mixing_plugin_decoder.estimators.regressor import ParameterRegressor
from mixing_plugin_decoder.plugins.chain import PluginChain


def chain_ranges(chain: PluginChain) -> dict[str, list[float]]:
    return {
        f"{i}:{plugin.name}:{key}": [float(lo), float(hi)]
        for i, plugin in enumerate(chain.plugins)
        for key, (lo, hi) in plugin.resolved_ranges().items()
    }


def load_for_chain(path: str | Path, chain: PluginChain) -> ParameterRegressor:
    """Load a regressor, refusing one trained on other features, controls or ranges."""
    model = ParameterRegressor.load(path)
    if model.meta.get("features") != FEATURE_VERSION:
        raise ValueError(
            f"{path} was trained by an older pipeline. Retrain it: "
            "uv run python scripts/download_assets.py --ensure-regressor --force"
        )
    if model.meta.get("param_names") != chain.free_param_names():
        raise ValueError(
            f"{path} predicts {model.meta.get('param_names')}, "
            f"but this chain has {chain.free_param_names()}"
        )
    if model.meta.get("param_ranges") != chain_ranges(chain):
        raise ValueError(f"{path} was trained with different parameter ranges")
    return model


def predict_params(
    model: ParameterRegressor,
    chain: PluginChain,
    dry: NDArray[np.floating],
    target: NDArray[np.floating],
    sample_rate: int,
    warmup: int = 0,
) -> dict[str, float]:
    feats = paired_features(dry, target, sample_rate, warmup=warmup)
    return chain.from_search(model.predict(feats[None, :])[0])
