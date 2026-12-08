"""Plugin chain builders (pedalboard built-ins + optional VST3)."""

from mixing_plugin_decoder.plugins.chain import PluginChain, PluginSpec
from mixing_plugin_decoder.plugins.pedalboard_effects import build_pedalboard_effect

__all__ = ["PluginChain", "PluginSpec", "build_pedalboard_effect"]
