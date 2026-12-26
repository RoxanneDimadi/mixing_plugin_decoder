"""Examples for the effect detector: random subsets of a fixed-order effect strip."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.data.pairs import (
    _STREAMS,
    PairConfig,
    effect_strength_db,
    set_level,
)
from mixing_plugin_decoder.data.pool import SourceGroup, load_excerpt
from mixing_plugin_decoder.embeddings.strip_features import strip_features
from mixing_plugin_decoder.plugins.chain import PluginChain, chain_from_config

MIN_GAIN_DB = 2.0


@dataclass(frozen=True)
class Strip:
    """Every effect the detector knows, in signal order."""

    chain: PluginChain
    probability: tuple[float, ...]
    slots: tuple[str | None, ...]
    single_share: float = 0.15
    untouched_share: float = 0.05

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.chain.plugins]

    def param_owner(self) -> NDArray[np.int64]:
        """Index of the effect each free parameter belongs to."""
        return np.array([int(n.split(":")[0]) for n in self.chain.free_param_names()])

    def rivals(self, index: int) -> set[int]:
        """Other effects that share this one's slot."""
        slot = self.slots[index]
        if slot is None:
            return set()
        return {i for i, s in enumerate(self.slots) if s == slot and i != index}

    def off(self, active: Iterable[int]) -> set[int]:
        return set(range(len(self.slots))) - set(active)

    def draw_active(self, rng: np.random.Generator) -> set[int]:
        kind = rng.random()
        if kind < self.untouched_share:
            return set()
        if kind < self.untouched_share + self.single_share:
            return {int(rng.integers(len(self.slots)))}
        active: set[int] = set()
        for index in rng.permutation(len(self.slots)):
            if rng.random() < self.probability[index] and not (
                self.rivals(int(index)) & active
            ):
                active.add(int(index))
        return active


@dataclass
class StripExample:
    dry: NDArray[np.float32]
    wet: NDArray[np.float32]
    active: set[int]
    params: dict[str, float]
    group: str
    family: str


@dataclass
class StripSet:
    x: NDArray[np.float32]
    on: NDArray[np.float32]
    y: NDArray[np.float32]  # search-space settings; only those of active effects count
    groups: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)


def strip_from_config(cfg: dict[str, Any]) -> Strip:
    items = cfg["chain"]
    data = cfg.get("data", {})
    return Strip(
        chain_from_config(items),
        tuple(float(i["probability"]) for i in items),
        tuple(i.get("slot") for i in items),
        float(data.get("single_effect_share", 0.15)),
        float(data.get("untouched_share", 0.05)),
    )


def audible_effects(
    strip: Strip,
    dry: NDArray[np.floating],
    wet: NDArray[np.floating],
    active: set[int],
    params: dict[str, float],
    cfg: PairConfig,
) -> set[int]:
    """Active effects whose removal changes the result. The rest count as off."""
    heard = set()
    for index in active:
        if strip.names[index] == "gain":
            if abs(params[f"{index}:gain:gain_db"]) >= MIN_GAIN_DB:
                heard.add(index)
            continue
        without = strip.chain.render(
            dry, cfg.sample_rate, params, bypass=strip.off(active - {index})
        )
        strength = effect_strength_db(wet[..., cfg.warmup :], without[..., cfg.warmup :])
        if strength >= cfg.min_effect_db:
            heard.add(index)
    return heard


def make_strip_example(
    index: int,
    *,
    split: str,
    groups: list[SourceGroup],
    strip: Strip,
    cfg: PairConfig,
    active: set[int] | None = None,
) -> StripExample:
    """Deterministic example ``index`` of a split; ``active`` fixes which effects run."""
    rng = np.random.default_rng([cfg.seed, 7, _STREAMS[split], index])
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
        wanted = strip.draw_active(rng) if active is None else active
        params = strip.chain.sample_random_params(rng, dry)
        wet = strip.chain.render(dry, cfg.sample_rate, params, bypass=strip.off(wanted))
        heard = audible_effects(strip, dry, wet, wanted, params, cfg)
        if heard != wanted:
            if active is not None:
                continue
            wet = strip.chain.render(
                dry, cfg.sample_rate, params, bypass=strip.off(heard)
            )
        if float(np.sqrt(np.mean(np.square(wet[..., cfg.warmup :])))) < 1e-4:
            continue
        return StripExample(dry, wet, heard, params, group.key, family)
    raise RuntimeError(f"No usable example found for {split} #{index}")


def _featurize(index: int, *, strip: Strip, cfg: PairConfig, **kwargs):
    ex = make_strip_example(index, strip=strip, cfg=cfg, **kwargs)
    on = np.zeros(len(strip.slots), np.float32)
    on[list(ex.active)] = 1
    x = strip_features(ex.dry, ex.wet, cfg.sample_rate, warmup=cfg.warmup)
    return x, on, strip.chain.to_search(ex.params), ex.group, ex.family


def build_strip_pairs(
    count: int,
    split: str,
    groups: list[SourceGroup],
    strip: Strip,
    cfg: PairConfig,
    workers: int = 1,
) -> StripSet:
    task = partial(_featurize, split=split, groups=groups, strip=strip, cfg=cfg)
    if workers <= 1:
        rows = [task(i) for i in range(count)]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(task, range(count), chunksize=16))
    x, on, y, keys, families = zip(*rows, strict=True)
    return StripSet(
        np.stack(x), np.stack(on), np.stack(y).astype(np.float32), list(keys), list(families)
    )
