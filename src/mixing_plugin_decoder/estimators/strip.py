"""Work out which effects were used, and their settings, from a dry/processed pair.

The detector gives a first answer. Each doubtful effect is then tried on and off, and
stays only if the re-render gets closer to the target. The settings are refined in the
same way, by rendering and comparing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.data.strip import Strip
from mixing_plugin_decoder.embeddings.strip_features import (
    band_levels,
    echo_peaks,
    strip_features,
)
from mixing_plugin_decoder.estimators.cmaes import cmaes_minimize
from mixing_plugin_decoder.estimators.eq_fit import EQ_EFFECTS, fit_eq
from mixing_plugin_decoder.estimators.objective import SpectralMatch
from mixing_plugin_decoder.estimators.strip_model import StripModel
from mixing_plugin_decoder.plugins.chain import PluginChain


@dataclass(frozen=True)
class StripSearch:
    budget: int = 800  # renders
    seed: int = 0
    try_below: float = 0.95  # test removing effects the detector is less sure of
    try_above: float = 0.05  # test adding effects it gives at least this chance
    # An extra effect always fits a little better, so it has to earn its place.
    min_gain_db: float = 0.02
    min_gain_share: float = 0.05


@dataclass
class StripEstimate:
    active: list[int]
    params: dict[str, float]  # keyed by position in the full strip
    loss: float
    untouched_loss: float
    probability: dict[str, float]
    renders: int = 0
    history: list[float] = field(default_factory=list)

    def as_chain(self, strip: Strip) -> tuple[PluginChain, dict[str, float]]:
        """Only the effects that are on, renumbered from 0."""
        chain = PluginChain([strip.chain.plugins[i] for i in self.active])
        params = {}
        for new, old in enumerate(self.active):
            for key, value in self.params.items():
                index, rest = key.split(":", 1)
                if int(index) == old:
                    params[f"{new}:{rest}"] = value
        return chain, params


def pick_effects(strip: Strip, probability: NDArray[np.floating]) -> set[int]:
    """Effects more likely on than off, keeping the likelier of two rivals."""
    active: set[int] = set()
    for index in np.argsort(-probability):
        if probability[index] > 0.5 and not strip.rivals(int(index)) & active:
            active.add(int(index))
    return active


class _Search:
    def __init__(self, dry, wet, strip: Strip, sample_rate: int, warmup: int, seed: int):
        self.dry, self.strip, self.sr, self.seed = dry, strip, sample_rate, seed
        self.match = SpectralMatch(wet, warmup=warmup)
        self.warmup = warmup
        self.target_bands = band_levels(wet[:, warmup:].mean(axis=0), sample_rate)
        # Bands far below the loudest say nothing reliable.
        loud = self.target_bands - self.target_bands.max()
        self.band_weight = np.clip((loud + 60) / 40, 0, 1)
        self.eqs = [i for i, name in enumerate(strip.names) if name in EQ_EFFECTS]
        self.owner = strip.param_owner()
        self.renders = 0
        self.history: list[float] = []

    def render(self, active: set[int], z: NDArray) -> NDArray:
        self.renders += 1
        return self.strip.chain.render(
            self.dry,
            self.sr,
            self.strip.chain.from_search(z),
            bypass=self.strip.off(active),
        )

    def eq_move(
        self, active: set[int], z: NDArray
    ) -> tuple[set[int], NDArray, float, int] | None:
        """Best single EQ to add, or to put in place of another, judged by rendering."""
        best = None
        missing = [i for i in self.eqs if i not in active]
        for dropped in (None, *(i for i in self.eqs if i in active)):
            base = active - {dropped}
            now = self.render(base, z)[:, self.warmup :].mean(axis=0)
            gap = self.target_bands - band_levels(now, self.sr)
            for index in missing:
                fit, explained = fit_eq(
                    self.strip.chain.plugins[index], gap, self.band_weight, self.sr
                )
                if explained < 0.1:
                    continue
                trial = z.copy()
                trial[self.owner == index] = fit
                value = self.loss(base | {index}, trial)
                if best is None or value < best[2]:
                    best = (base | {index}, trial, value, index)
        return best

    def loss(self, active: set[int], z: NDArray) -> float:
        audio = self.render(active, z)
        value = self.match.distance(audio)
        self.history.append(value)
        return value

    def refine(
        self,
        active: set[int],
        z: NDArray,
        loss: float,
        budget: int,
        sigma: float,
        only: set[int] | None = None,
    ) -> tuple[NDArray, float]:
        """Tune the settings of ``only`` (default: all active effects)."""
        dims = np.flatnonzero(np.isin(self.owner, sorted(only or active)))
        if dims.size == 0 or budget < 4:
            return z, loss

        def objective(v: NDArray) -> float:
            trial = z.copy()
            trial[dims] = np.clip(v[: dims.size], 0, 1)
            return self.loss(active, trial)

        # CMA-ES needs two dimensions, so a lone knob gets an idle partner.
        start = z[dims] if dims.size > 1 else np.append(z[dims], 0.5)
        self.seed += 1
        best, best_loss, _ = cmaes_minimize(
            objective, start.size, budget, self.seed, x0=start, sigma0=sigma
        )
        if best_loss >= loss:
            return z, loss
        out = z.copy()
        out[dims] = best[: dims.size]
        return out, best_loss


def estimate_strip(
    dry: NDArray[np.floating],
    wet: NDArray[np.floating],
    strip: Strip,
    model: StripModel,
    sample_rate: int,
    warmup: int = 0,
    config: StripSearch | None = None,
) -> StripEstimate:
    cfg = config or StripSearch()
    n = min(dry.shape[-1], wet.shape[-1])
    dry, wet = dry[..., :n], wet[..., :n]
    feats = strip_features(dry, wet, sample_rate, warmup=warmup)
    prob, settings = (v[0] for v in model.predict(feats[None]))
    run = _Search(dry, wet, strip, sample_rate, warmup, cfg.seed * 1000)
    z = settings.astype(np.float64)
    active = pick_effects(strip, prob)
    untouched = run.match.distance(dry)

    names = strip.names
    free = strip.chain.free_param_names()
    if "delay" in names:
        # Echo times can be read off the impulse response far more finely than the
        # network can say them, and a search cannot find them from far away.
        d = names.index("delay")
        at = free.index(f"{d}:delay:delay_seconds")
        lo, hi = strip.chain.plugins[d].resolved_ranges()["delay_seconds"]
        times, _, _ = echo_peaks(
            dry[:, warmup:].mean(axis=0), wet[:, warmup:].mean(axis=0), sample_rate
        )
        options = [z[at], *(np.clip((times - lo) / (hi - lo), 0, 1))]
        trials = []
        for option in options:
            z[at] = option
            trials.append(run.loss(active | {d}, z))
        z[at] = options[int(np.argmin(trials))]

    loss = run.loss(active, z)
    z, loss = run.refine(active, z, loss, int(0.35 * cfg.budget), 0.08)

    def worth_it(simpler: float, fuller: float) -> bool:
        return simpler - fuller > max(cfg.min_gain_db, cfg.min_gain_share * simpler)

    step = max(16, cfg.budget // 20)
    limit = int(0.75 * cfg.budget)
    order = np.argsort(np.abs(prob - 0.5))  # most doubtful first
    for index in map(int, order):
        if run.renders >= limit:
            break
        if index in active and prob[index] < cfg.try_below:
            fewer = active - {index}
            z_try, loss_try = run.refine(fewer, z, run.loss(fewer, z), step, 0.05)
            if not worth_it(loss_try, loss):
                active, z, loss = fewer, z_try, loss_try
        elif index not in active and prob[index] > cfg.try_above:
            rivals = strip.rivals(index) & active
            more = (active - rivals) | {index}
            z_try, loss_try = run.refine(
                more, z, run.loss(more, z), step, 0.1, only={index}
            )
            better = loss_try < loss if rivals else worth_it(loss, loss_try)
            if better:
                active, z, loss = more, z_try, loss_try

    # Then EQ the detector missed, or put down to the wrong kind of filter.
    for _ in range(4):
        if run.renders >= limit:
            break
        move = run.eq_move(active, z)
        if move is None:
            break
        more, z_try, loss_try, index = move
        z_try, loss_try = run.refine(more, z_try, loss_try, step, 0.05, only={index})
        if not worth_it(loss, loss_try):
            break
        active, z, loss = more, z_try, loss_try
    z, loss = run.refine(active, z, loss, cfg.budget - run.renders, 0.04)

    return StripEstimate(
        active=sorted(active),
        params=strip.chain.from_search(z),
        loss=loss,
        untouched_loss=untouched,
        probability={name: float(p) for name, p in zip(names, prob, strict=True)},
        renders=run.renders,
        history=run.history,
    )
