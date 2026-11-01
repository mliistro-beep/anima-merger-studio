"""Helper shared by the integration tests that need the inspection of the real files."""

from functools import cache
from pathlib import Path

from anima_merger.core.inspect import InspectResult, inspect_paths


@cache
def real_result(dirs: tuple[Path, ...]) -> InspectResult:
    """The inspection of `dirs`, done once per run whoever asks."""
    return inspect_paths(dirs)
