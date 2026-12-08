"""Ordered plugin chain with normalized parameter vectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pedalboard import Pedalboard

from mixing_plugin_decoder.plugins.pedalboard_effects import (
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
        """Parameters that often cannot be identified from audio alone."""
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

    def sample_random_params(self, rng: np.random.Generator) -> dict[str, float]:
        z = rng.random(self.vector_size())
        return self.denormalize(z)

    def build_board(
        self,
        params: dict[str, float] | None = None,
        *,
        allow_vst3: bool = False,
    ) -> Pedalboard:
        board = Pedalboard()
        for i, plugin in enumerate(self.plugins):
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
    ) -> NDArray[np.float32]:
        board = self.build_board(params, allow_vst3=allow_vst3)
        mono_or_stereo = np.asarray(audio, dtype=np.float32)
        processed = board(mono_or_stereo, sample_rate)
        return np.asarray(processed, dtype=np.float32)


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
