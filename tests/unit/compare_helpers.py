"""Helpers of the comparison tests: two constant-valued models and the hand-computed sizes."""

from collections.abc import Callable
from pathlib import Path

from anima_merger.core.analyze_compare import compare_checkpoints
from anima_merger.core.analyze_compare_types import Comparison, DistanceStats
from anima_merger.core.io import read_header
from tests.synthetic import PREFIX_BASE, checkpoint_layout
from tests.unit.analyze_helpers import count_of, write_model


def params(canonical_start: str, blocks: int = 28, prefix: str = PREFIX_BASE) -> int:
    """Parameters of the tensors of the layout whose canonical key starts with the text."""
    return sum(
        count_of(shape)
        for key, shape in checkpoint_layout(blocks, prefix=prefix).items()
        if key[len(prefix) :].startswith(canonical_start)
    )


def make(
    tmp_path: Path,
    a: Callable[[str, tuple[int, ...]], float] | None = None,
    b: Callable[[str, tuple[int, ...]], float] | None = None,
    *,
    a_options: dict[str, object] | None = None,
    b_options: dict[str, object] | None = None,
) -> Comparison:
    path_a = write_model(tmp_path / "a.safetensors", fill=a, **(a_options or {}))  # type: ignore[arg-type]
    path_b = write_model(tmp_path / "b.safetensors", fill=b, **(b_options or {}))  # type: ignore[arg-type]
    return compare_checkpoints(read_header(path_a), read_header(path_b))


def stats_of(stats: DistanceStats | None) -> DistanceStats:
    assert stats is not None
    return stats
