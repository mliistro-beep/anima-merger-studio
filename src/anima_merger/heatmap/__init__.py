"""Heat maps of a measure per block: the data model, the builders from the results of the
commands, and the terminal rendering. No Qt, no torch (the GUI draws the same data itself)."""

from anima_merger.heatmap.build_checkpoint import heatmap_from_checkpoint
from anima_merger.heatmap.build_compare import heatmap_from_comparison
from anima_merger.heatmap.build_compat import heatmaps_from_pair
from anima_merger.heatmap.build_epochs import heatmap_from_epochs
from anima_merger.heatmap.build_lora import heatmap_from_lora
from anima_merger.heatmap.errors import HeatmapError, InvalidHeatmapData, NothingToMap
from anima_merger.heatmap.levels import DIVERGING_STEPS, LEVELS
from anima_merger.heatmap.model import Heatmap, HeatRow, Legend, Mode, Reading, ScaleKind
from anima_merger.heatmap.palette import DIVERGING, SEQUENTIAL
from anima_merger.heatmap.render import render
from anima_merger.heatmap.terminal import ColorMode, detect_color_mode, terminal_width

__all__ = [
    "DIVERGING",
    "DIVERGING_STEPS",
    "LEVELS",
    "SEQUENTIAL",
    "ColorMode",
    "HeatRow",
    "Heatmap",
    "HeatmapError",
    "InvalidHeatmapData",
    "Legend",
    "Mode",
    "NothingToMap",
    "Reading",
    "ScaleKind",
    "detect_color_mode",
    "heatmap_from_checkpoint",
    "heatmap_from_comparison",
    "heatmap_from_epochs",
    "heatmap_from_lora",
    "heatmaps_from_pair",
    "render",
    "terminal_width",
]
