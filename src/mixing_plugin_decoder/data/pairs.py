"""Turn dry sources into labelled (dry, wet, settings) examples."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.data.pool import SourceGroup, load_excerpt
from mixing_plugin_decoder.embeddings.paired import paired_features
from mixing_plugin_decoder.plugins.chain import PluginChain

# Each split draws from its own random stream, so no settings or excerpts repeat.
_STREAMS = {"train": 0, "val": 1, "test": 2, "unseen": 3}


@dataclass(frozen=True)
class PairConfig:
    sample_rate: int = 44100
    clip_seconds: float = 4.0
    # Rendered, then dropped: at its start a clip has no reverb tail or compressor
    # state yet, unlike any excerpt of a real song.
    warmup_seconds: float = 1.0
    level_db: tuple[float, float] = (-30.0, -12.0)  # dry RMS, dBFS
    # Redraw when removing a plugin changes the result by less than this (a pure level
    # change does not count). Such an example has a label but no evidence for it.
    min_effect_db: float = -30.0
    seed: int = 0

    @property
    def warmup(self) -> int:
        return int(self.warmup_seconds * self.sample_rate)


@dataclass
class Example:
    dry: NDArray[np.float32]
    wet: NDArray[np.float32]
    params: dict[str, float]
    group: str
    family: str


@dataclass
class PairSet:
    x: NDArray[np.float32]
    y: NDArray[np.float32]  # search-space settings, see PluginChain.to_search
    groups: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)


def set_level(
    dry: NDArray[np.floating], rng: np.random.Generator, level_db: tuple[float, float]
) -> NDArray[np.float32]:
    """Random RMS level with the peak kept under -1 dBFS."""
    rms = float(np.sqrt(np.mean(np.square(dry)))) + 1e-12
    gain = 10 ** (rng.uniform(*level_db) / 20) / rms
    peak = float(np.max(np.abs(dry))) + 1e-12
    return (dry * min(gain, 0.89 / peak)).astype(np.float32)


def effect_strength_db(
    with_plugin: NDArray[np.floating], without: NDArray[np.floating]
) -> float:
    """Level of what a plugin added, relative to the output, ignoring plain gain."""
    a = np.asarray(without, dtype=np.float64).ravel()
    b = np.asarray(with_plugin, dtype=np.float64).ravel()
    scale = float(a @ b) / (float(a @ a) + 1e-20)
    residual = b - scale * a
    return float(10 * np.log10((residual @ residual + 1e-20) / (b @ b + 1e-20)))


def all_plugins_audible(
    chain: PluginChain,
    dry: NDArray[np.floating],
    wet: NDArray[np.floating],
    params: dict[str, float],
    cfg: PairConfig,
) -> bool:
    kept = wet[..., cfg.warmup :]
    if float(np.sqrt(np.mean(np.square(kept)))) < 1e-4:
        return False
    for index in range(len(chain.plugins)):
        bypassed = chain.render(dry, cfg.sample_rate, params, bypass=index)
        if effect_strength_db(kept, bypassed[..., cfg.warmup :]) < cfg.min_effect_db:
            return False
    return True


def make_example(
    index: int,
    *,
    split: str,
    groups: list[SourceGroup],
    chain: PluginChain,
    cfg: PairConfig,
) -> Example:
    """Deterministic example ``index`` of a split.

    Families are drawn evenly, then groups within one, so a large dataset does not
    drown out a small one.
    """
    rng = np.random.default_rng([cfg.seed, _STREAMS[split], index])
    families = sorted({g.family for g in groups})
    seconds = cfg.clip_seconds + cfg.warmup_seconds
    for _ in range(200):
        family = families[int(rng.integers(len(families)))]
        members = [g for g in groups if g.family == family]
        group = members[int(rng.integers(len(members)))]
        raw = load_excerpt(group, rng, seconds, cfg.sample_rate)
        if raw is None:
            continue
        dry = set_level(raw, rng, cfg.level_db)
        params = chain.sample_random_params(rng, dry)
        wet = chain.render(dry, cfg.sample_rate, params)
        if all_plugins_audible(chain, dry, wet, params, cfg):
            return Example(dry, wet, params, group.key, family)
    raise RuntimeError(f"No audible example found for {split} #{index}")


def _featurize(
    index: int, *, chain: PluginChain, cfg: PairConfig, **kwargs
) -> tuple[NDArray[np.float32], NDArray[np.float64], str, str]:
    ex = make_example(index, chain=chain, cfg=cfg, **kwargs)
    feats = paired_features(ex.dry, ex.wet, cfg.sample_rate, warmup=cfg.warmup)
    return feats, chain.to_search(ex.params), ex.group, ex.family


def build_pairs(
    count: int,
    split: str,
    groups: list[SourceGroup],
    chain: PluginChain,
    cfg: PairConfig,
    workers: int = 1,
) -> PairSet:
    task = partial(_featurize, split=split, groups=groups, chain=chain, cfg=cfg)

    def collect(rows: Iterator) -> PairSet:
        xs, ys, keys, families = zip(*rows, strict=True)
        return PairSet(
            np.stack(xs), np.stack(ys).astype(np.float32), list(keys), list(families)
        )

    if workers <= 1:
        return collect(map(task, range(count)))
    with ProcessPoolExecutor(workers) as pool:
        return collect(pool.map(task, range(count), chunksize=16))
