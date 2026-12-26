"""Embeddings, ITO, regressor with synthetic audio."""

from __future__ import annotations

import numpy as np

from mixing_plugin_decoder.data.synthetic import make_synthetic_clip
from mixing_plugin_decoder.embeddings.base import (
    get_embedding_backend,
    pairwise_distance,
)
from mixing_plugin_decoder.estimators.ito import ITOConfig, run_ito
from mixing_plugin_decoder.estimators.regressor import ParameterRegressor, pair_feature
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec


def test_mel_embedding_dim_stable() -> None:
    emb = get_embedding_backend("mel_stats")
    a = make_synthetic_clip(seconds=0.3, kind="mix", seed=0)
    v1 = emb.embed(a, 44100)
    v2 = emb.embed(a, 44100)
    assert v1.shape == v2.shape
    assert pairwise_distance(v1, v2) == 0.0


def test_ito_random_runs() -> None:
    chain = PluginChain([PluginSpec(name="gain")])
    dry = make_synthetic_clip(seconds=0.2, kind="sine", seed=1)
    true = {"0:gain:gain_db": 6.0}
    target = chain.render(dry, 44100, true)
    result = run_ito(
        dry,
        target,
        chain,
        get_embedding_backend("mel_stats"),
        44100,
        ITOConfig(optimizer="random", budget=8, seed=0),
    )
    assert result.best_vector.shape == (1,)
    assert len(result.history) == 8
    assert result.warm_started is False


def test_ito_warm_start_flag() -> None:
    chain = PluginChain([PluginSpec(name="gain")])
    dry = make_synthetic_clip(seconds=0.2, kind="sine", seed=2)
    true = {"0:gain:gain_db": -3.0}
    target = chain.render(dry, 44100, true)
    x0 = chain.normalize(true)
    result = run_ito(
        dry,
        target,
        chain,
        get_embedding_backend("mel_stats"),
        44100,
        ITOConfig(optimizer="random", budget=4, seed=0, x0=x0),
    )
    assert result.warm_started is True
    assert result.best_loss <= 1e-6


def test_regressor_fit_predict() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 16)).astype(np.float32)
    y = rng.random((32, 3)).astype(np.float32)
    model = ParameterRegressor(16, 3).fit(x, y)
    pred = model.predict(x[:4])
    assert pred.shape == (4, 3)
    assert np.all((pred >= -0.1) & (pred <= 1.1))


def test_pair_feature_concat() -> None:
    a = np.ones(4, dtype=np.float32)
    b = np.zeros(4, dtype=np.float32)
    feat = pair_feature(a, b)
    assert feat.shape[0] == 16


def test_regressor_save_load(tmp_path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(24, 8)).astype(np.float32)
    y = rng.random((24, 2)).astype(np.float32)
    model = ParameterRegressor(8, 2).fit(x, y)
    path = tmp_path / "regressor.pt"
    model.save(path, meta={"param_names": ["a", "b"]})
    loaded = ParameterRegressor.load(path)
    pred = loaded.predict(x[:3])
    assert pred.shape == (3, 2)
    assert loaded.meta.get("param_names") == ["a", "b"]


def test_propose_effects_ranks_something() -> None:
    from mixing_plugin_decoder.estimators.propose import propose_effects

    chain = PluginChain([PluginSpec(name="distortion")])
    dry = make_synthetic_clip(seconds=0.25, kind="mix", seed=3)
    true = chain.sample_random_params(np.random.default_rng(0))
    target = chain.render(dry, 44100, true)
    proposals = propose_effects(
        dry,
        target,
        get_embedding_backend("mel_stats"),
        44100,
        candidates=["distortion", "gain", "chorus"],
        top_k=2,
        budget_per_effect=6,
        seed=0,
    )
    assert proposals
    assert proposals[0].effect in {"distortion", "gain", "chorus"}
