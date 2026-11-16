"""The `--heatmap` option of `analyze`, `compare` and `compat`: the map is appended to the report.

The lines are drawn by `anima_merger.heatmap` and printed through the central printer like every
other line, so `--events` carries them as `line` events. Colours only on a real terminal that has
them and without `NO_COLOR`; in `--events` mode and when the output is a file or a pipe, always
the characters `▁▂▃▄▅▆▇█`, never an escape code (a program that reads the lines would show the
codes as garbage). A result that cannot be drawn is told in one line, never an error: the
report above is complete.
"""

import os
import sys
from collections.abc import Callable, Sequence

from anima_merger.cli import print_lines
from anima_merger.cli_events import active_sink
from anima_merger.heatmap import (
    ColorMode,
    Heatmap,
    HeatmapError,
    detect_color_mode,
    render,
    terminal_width,
)
from anima_merger.heatmap.render import plain
from anima_merger.heatmap.terminal import DEFAULT_WIDTH

_NOT_DRAWN = "Heat map: not drawn: {reason}"


def _stdout_is_tty() -> bool:
    return sys.stdout.isatty()


def _color_and_width() -> tuple[ColorMode, int]:
    if active_sink() is not None:  # a program reads the lines: no escape codes, a fixed width
        return ColorMode.NONE, DEFAULT_WIDTH
    return detect_color_mode(os.environ, is_tty=_stdout_is_tty()), terminal_width(os.environ)


def heatmap_lines(heatmaps: Sequence[Heatmap]) -> list[str]:
    """The lines of the maps, each map after an empty line."""
    color, width = _color_and_width()
    lines: list[str] = []
    for heatmap in heatmaps:
        lines += ["", *render(heatmap, width=width, color=color)]
    return lines


def print_heatmaps(build: Callable[[], Sequence[Heatmap]]) -> None:
    """Build the maps and print them after the report; a result that cannot be drawn (nothing to
    draw, or data the map refuses) prints the reason in one line, and the command goes on (the
    report and its files do not depend on the map)."""
    try:
        lines = heatmap_lines(build())
    except HeatmapError as error:
        lines = ["", _NOT_DRAWN.format(reason=plain(str(error)))]
    print_lines(lines)
