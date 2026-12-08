"""Dataset rendering, song-based splits, and data-quality checks."""

from mixing_plugin_decoder.data.aalto import discover_aalto_pairs
from mixing_plugin_decoder.data.musdb import discover_musdb
from mixing_plugin_decoder.data.quality import run_data_quality_checks
from mixing_plugin_decoder.data.splits import song_based_split
from mixing_plugin_decoder.data.synthetic import make_synthetic_clip

__all__ = [
    "discover_aalto_pairs",
    "discover_musdb",
    "make_synthetic_clip",
    "run_data_quality_checks",
    "song_based_split",
]
