"""The expected failures of the heat map package: the message says what is wrong and what to do."""

from anima_merger.core.errors import AnimaMergerError


class HeatmapError(AnimaMergerError):
    """The base of the failures of the heat map package."""


class InvalidHeatmapData(HeatmapError):
    """The data of a map cannot be drawn: a value that is not a finite number, a negative value
    on a scale that starts at zero, a row of the wrong length, a block that does not exist."""


class NothingToMap(HeatmapError):
    """The result holds no measure to draw (the weights were not read, a LoRA variant, ...). The
    message says why and what to do; the command line prints it as a line, not as a failure."""
