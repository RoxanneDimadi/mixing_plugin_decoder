"""Propose which mixer effects are present by scoring single-effect fits.

Given dry + target audio, try each pedalboard built-in alone with a small ITO
budget and rank by how much embedding distance drops. This is the lightweight
"detect mixer effects" path that feeds a chain into the existing ST-ITO / regressor
estimators — it does not replace parameter recovery.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mixing_plugin_decoder.embeddings.base import EmbeddingBackend, pairwise_distance
from mixing_plugin_decoder.estimators.ito import ITOConfig, run_ito
from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec
from mixing_plugin_decoder.plugins.pedalboard_effects import BUILTIN_EFFECTS


@dataclass
class EffectProposal:
    effect: str
    score: float
    best_loss: float
    baseline_loss: float
    best_params: dict[str, float]


def propose_effects(
    dry: NDArray[np.floating],
    target: NDArray[np.floating],
    embedder: EmbeddingBackend,
    sample_rate: int,
    *,
    candidates: list[str] | None = None,
    top_k: int = 3,
    budget_per_effect: int = 24,
    seed: int = 0,
) -> list[EffectProposal]:
    """Rank pedalboard effects by fit improvement vs dry→target."""
    names = candidates or [
        n
        for n in (
            "compressor",
            "reverb",
            "distortion",
            "delay",
            "chorus",
            "phaser",
            "lowpass",
            "highpass",
            "peak_eq",
            "gain",
        )
        if n in BUILTIN_EFFECTS
    ]
    baseline_emb = embedder.embed(dry, sample_rate)
    target_emb = embedder.embed(target, sample_rate)
    baseline_loss = pairwise_distance(baseline_emb, target_emb)

    proposals: list[EffectProposal] = []
    for i, name in enumerate(names):
        chain = PluginChain([PluginSpec(name=name)])
        result = run_ito(
            dry,
            target,
            chain,
            embedder,
            sample_rate,
            ITOConfig(
                optimizer="random",
                budget=budget_per_effect,
                seed=seed + i,
                objective="embedding",
            ),
        )
        # Higher score = larger reduction vs leaving the dry clip unchanged.
        score = float(baseline_loss - result.best_loss)
        proposals.append(
            EffectProposal(
                effect=name,
                score=score,
                best_loss=float(result.best_loss),
                baseline_loss=float(baseline_loss),
                best_params=result.best_params,
            )
        )

    proposals.sort(key=lambda p: p.score, reverse=True)
    return proposals[: max(1, top_k)]


def proposals_to_chain(proposals: list[EffectProposal]) -> PluginChain:
    """Build an ordered PluginChain from ranked proposals (keep positive scores)."""
    kept = [p for p in proposals if p.score > 0] or proposals[:1]
    # Prefer a mix-friendly order when composing multiple detections.
    preferred = [
        "highpass",
        "distortion",
        "compressor",
        "chorus",
        "phaser",
        "delay",
        "reverb",
        "lowpass",
        "peak_eq",
        "gain",
    ]
    order = {name: i for i, name in enumerate(preferred)}
    kept = sorted(kept, key=lambda p: order.get(p.effect, 99))
    return PluginChain([PluginSpec(name=p.effect) for p in kept])
