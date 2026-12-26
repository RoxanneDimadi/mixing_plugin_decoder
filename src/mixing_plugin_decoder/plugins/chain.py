"""Ordered plugin chain with normalized parameter vectors."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pedalboard import Pedalboard

from mixing_plugin_decoder.plugins.pedalboard_effects import (
    CUSTOM_EFFECTS,
    FIXED_PARAMS,
    LOG_SCALED_PARAMS,
    NON_IDENTIFIABLE_HINTS,
    build_pedalboard_effect,
    default_param_ranges,
)


@dataclass
class PluginSpec:
    """One plugin in the chain."""

    name: str
    source: str = "pedalboard"  # pedalboard | waves | fabfilter
    params: dict[str, Any] = field(default_factory=dict)
    param_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)

    def resolved_ranges(self) -> dict[str, tuple[float, float]]:
        if self.param_ranges:
            return self.param_ranges
        if self.source == "pedalboard":
            return default_param_ranges(self.name)
        # Third-party ranges must be supplied in YAML / discovery.
        return dict(self.param_ranges)


@dataclass
class PluginChain:
    """Ordered chain; supports render + normalize/denormalize of parameters."""

    plugins: list[PluginSpec]

    def param_names(self) -> list[str]:
        names: list[str] = []
        for i, plugin in enumerate(self.plugins):
            for key in plugin.resolved_ranges():
                names.append(f"{i}:{plugin.name}:{key}")
        return names

    def non_identifiable_params(self) -> list[str]:
        """Parameters that cannot be identified from audio, so are not scored."""
        flagged: list[str] = []
        for i, plugin in enumerate(self.plugins):
            hints = NON_IDENTIFIABLE_HINTS.get(plugin.name.lower(), set())
            for key in plugin.resolved_ranges():
                if key in hints:
                    flagged.append(f"{i}:{plugin.name}:{key}")
        return flagged

    def vector_size(self) -> int:
        return len(self.param_names())

    def normalize(self, values: dict[str, float]) -> NDArray[np.float64]:
        out: list[float] = []
        for i, plugin in enumerate(self.plugins):
            for key, (lo, hi) in plugin.resolved_ranges().items():
                full = f"{i}:{plugin.name}:{key}"
                raw = float(values.get(full, values.get(key, lo)))
                if hi == lo:
                    out.append(0.0)
                else:
                    out.append(float(np.clip((raw - lo) / (hi - lo), 0.0, 1.0)))
        return np.asarray(out, dtype=np.float64)

    def denormalize(self, vector: NDArray[np.floating]) -> dict[str, float]:
        vec = np.asarray(vector, dtype=np.float64).ravel()
        if vec.size != self.vector_size():
            raise ValueError(
                f"Expected vector of size {self.vector_size()}, got {vec.size}"
            )
        out: dict[str, float] = {}
        idx = 0
        for i, plugin in enumerate(self.plugins):
            for key, (lo, hi) in plugin.resolved_ranges().items():
                x = float(np.clip(vec[idx], 0.0, 1.0))
                out[f"{i}:{plugin.name}:{key}"] = lo + x * (hi - lo)
                idx += 1
        return out

    def _axes(self) -> list[tuple[str, str, str, float, float]]:
        """(full name, plugin, key, low, high) for every parameter, in vector order."""
        return [
            (f"{i}:{plugin.name}:{key}", plugin.name.lower(), key, lo, hi)
            for i, plugin in enumerate(self.plugins)
            for key, (lo, hi) in plugin.resolved_ranges().items()
        ]

    def fixed_params(self) -> dict[str, float]:
        """Parameters pinned to one value (never sampled or searched)."""
        return {
            full: FIXED_PARAMS[plugin][key]
            for full, plugin, key, _, _ in self._axes()
            if key in FIXED_PARAMS.get(plugin, {})
        }

    def free_param_names(self) -> list[str]:
        fixed = self.fixed_params()
        return [name for name in self.param_names() if name not in fixed]

    def to_search(self, params: dict[str, float]) -> NDArray[np.float64]:
        """Native values -> unit vector over the free parameters.

        Unlike ``normalize`` (the linear 0-1 scale the VST protocol uses), this skips
        fixed parameters and puts ratio-like ones on a log axis.
        """
        fixed = self.fixed_params()
        out = []
        for full, _, key, lo, hi in self._axes():
            if full in fixed:
                continue
            value = float(np.clip(params.get(full, lo), lo, hi))
            if hi == lo:
                out.append(0.0)
            elif key in LOG_SCALED_PARAMS and lo > 0:
                out.append(float(np.log(value / lo) / np.log(hi / lo)))
            else:
                out.append((value - lo) / (hi - lo))
        return np.asarray(out, dtype=np.float64)

    def from_search(self, vector: NDArray[np.floating]) -> dict[str, float]:
        """Inverse of ``to_search``; fixed parameters take their pinned value."""
        vec = np.clip(np.asarray(vector, dtype=np.float64).ravel(), 0.0, 1.0)
        fixed = self.fixed_params()
        if vec.size != len(self.param_names()) - len(fixed):
            raise ValueError(
                f"Expected {len(self.free_param_names())} free parameters, got {vec.size}"
            )
        values = iter(vec)
        out: dict[str, float] = {}
        for full, _, key, lo, hi in self._axes():
            if full in fixed:
                out[full] = fixed[full]
                continue
            x = float(next(values))
            if key in LOG_SCALED_PARAMS and lo > 0:
                out[full] = float(lo * (hi / lo) ** x)
            else:
                out[full] = lo + x * (hi - lo)
        return out

    def sample_random_params(
        self,
        rng: np.random.Generator,
        dry: NDArray[np.floating] | None = None,
    ) -> dict[str, float]:
        """Draw settings uniformly on the search axes, with fixed parameters pinned.

        With ``dry``, compressor thresholds are drawn 3-30 dB below that clip's peak.
        An absolute draw often lands above the signal, where the compressor does
        nothing and its other settings cannot be learned or scored.
        """
        params = self.from_search(rng.random(len(self.free_param_names())))
        if dry is not None:
            peak_db = 20 * np.log10(max(float(np.max(np.abs(dry))), 1e-6))
            for full, _, key, lo, hi in self._axes():
                if key == "threshold_db":
                    drawn = peak_db - rng.uniform(3.0, 30.0)
                    params[full] = float(np.clip(drawn, lo, hi))
        return params

    def build_effects(
        self,
        params: dict[str, float] | None = None,
        *,
        allow_vst3: bool = False,
        bypass: int | Collection[int] | None = None,
    ) -> list[Any]:
        skipped = {bypass} if isinstance(bypass, int) else set(bypass or ())
        board: list[Any] = []
        for i, plugin in enumerate(self.plugins):
            if i in skipped:
                continue
            source = plugin.source.lower().strip()
            if source != "pedalboard":
                if not allow_vst3:
                    raise NotImplementedError(
                        f"Plugin {plugin.name!r} source={plugin.source!r} needs a "
                        "local VST3. For dry-run / CI use source=pedalboard, or set "
                        "WAVES_VST3_PATH / FABFILTER_VST3_PATH and allow_vst3=True."
                    )
                from mixing_plugin_decoder.plugins.vst3 import load_vst3_plugin

                vendor = "waves" if source.startswith("wave") else "fabfilter"
                effect = load_vst3_plugin(vendor=vendor)
                # Best-effort: set numeric params by name when the host exposes them.
                if params:
                    for key in plugin.resolved_ranges():
                        full = f"{i}:{plugin.name}:{key}"
                        if full in params and hasattr(effect, key):
                            setattr(effect, key, params[full])
                board.append(effect)
                continue
            kwargs: dict[str, Any] = {}
            for key in plugin.resolved_ranges():
                full = f"{i}:{plugin.name}:{key}"
                if params and full in params:
                    kwargs[key] = params[full]
                elif key in plugin.params:
                    kwargs[key] = plugin.params[key]
            board.append(build_pedalboard_effect(plugin.name, kwargs))
        return board

    def render(
        self,
        audio: NDArray[np.floating],
        sample_rate: int,
        params: dict[str, float] | None = None,
        *,
        allow_vst3: bool = False,
        bypass: int | Collection[int] | None = None,
    ) -> NDArray[np.float32]:
        """Run the chain; ``bypass`` skips the plugin or plugins at those positions."""
        effects = self.build_effects(params, allow_vst3=allow_vst3, bypass=bypass)
        out = np.asarray(audio, dtype=np.float32)
        custom = tuple(CUSTOM_EFFECTS.values())
        for is_custom, run in groupby(effects, key=lambda e: isinstance(e, custom)):
            if is_custom:
                for effect in run:
                    out = effect(out, sample_rate)
            else:
                out = Pedalboard(list(run))(out, sample_rate)
        return np.array(out, dtype=np.float32)


def chain_from_config(plugins_cfg: list[dict[str, Any]]) -> PluginChain:
    specs: list[PluginSpec] = []
    for item in plugins_cfg:
        ranges_raw = item.get("param_ranges") or {}
        ranges = {
            k: (float(v[0]), float(v[1])) for k, v in ranges_raw.items()
        }
        specs.append(
            PluginSpec(
                name=str(item["name"]),
                source=str(item.get("source", "pedalboard")),
                params=dict(item.get("params") or {}),
                param_ranges=ranges,
            )
        )
    return PluginChain(plugins=specs)
