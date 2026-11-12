"""by_block and by_component: the heatmap cells added up, for the command line and the GUI."""

import math
from pathlib import Path

import pytest

from anima_merger.core.analyze_types import NameList
from anima_merger.core.arch import build_profile, lora_generation
from anima_merger.core.blockmap import lora_block_map
from anima_merger.core.io import read_header
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_types import CellRow, TextEncoderTotals, WeightMeasures
from anima_merger.core.lora_analysis_views import by_block, by_component
from anima_merger.core.lora_format import parse_lora
from tests.synthetic import write_lora


def measures(cells: tuple[CellRow, ...], blocks: int) -> WeightMeasures:
    total = math.fsum(c.energy for c in cells)
    return WeightMeasures(
        blocks, cells, len(cells), total, math.sqrt(total), TextEncoderTotals(0, 0.0, 0.0),
        1.0, 0.0, 0, NameList(), NameList(),
    )  # fmt: skip


def cell(
    block: int | None, component: str | None, energy: float, group: str | None = None
) -> CellRow:
    return CellRow(block, component, group, 1, energy, math.sqrt(energy), 0.0)


CELLS = (
    cell(0, "self_attn", 4.0),
    cell(0, "mlp", 4.0),
    cell(2, "self_attn", 8.0),
    cell(2, "adaln", 16.0),
    cell(None, None, 8.0, group="llm_adapter"),
)


def test_by_block_has_one_entry_per_block_and_adds_the_components() -> None:
    blocks = by_block(measures(CELLS, 4))
    assert len(blocks) == 4
    assert [b.energy for b in blocks] == [8.0, 0.0, 24.0, 0.0]
    assert blocks[2].norm == pytest.approx(math.sqrt(24.0))


def test_the_shares_are_over_the_energy_of_the_whole_dit_extras_included() -> None:
    blocks = by_block(measures(CELLS, 4))
    assert [b.share for b in blocks] == pytest.approx([8 / 40, 0.0, 24 / 40, 0.0])
    components = by_component(measures(CELLS, 4))
    assert components["self_attn"].share == pytest.approx(12 / 40)


def test_by_component_follows_the_layout_order_and_skips_the_extra_cells() -> None:
    components = by_component(measures(CELLS, 4))
    assert list(components) == ["self_attn", "cross_attn", "mlp", "adaln"]
    assert [c.energy for c in components.values()] == [12.0, 0.0, 4.0, 16.0]


def test_a_lora_without_energy_has_zero_shares() -> None:
    zero = measures((cell(0, "mlp", 0.0),), 2)
    assert [b.share for b in by_block(zero)] == [0.0, 0.0]
    assert all(c.share == 0.0 for c in by_component(zero).values())


def test_a_cell_past_the_block_count_is_refused() -> None:
    with pytest.raises(ValueError, match="block"):
        by_block(measures((cell(5, "mlp", 1.0),), 2))


def test_the_views_equal_those_of_the_block_map(tmp_path: Path) -> None:
    path = write_lora(
        tmp_path / "l.safetensors", blocks=28, modules="with_adaln", values="random", dtype="F32"
    )
    header = read_header(path)
    weights = analyze_lora(header).weights
    assert weights is not None
    block_map = lora_block_map(header, parse_lora(header, build_profile(lora_generation())))
    assert len(by_block(weights)) == 28
    for mine, theirs in zip(by_block(weights), block_map.by_block(), strict=True):
        assert mine.energy == pytest.approx(theirs.energy, rel=1e-6)
        assert mine.share == pytest.approx(theirs.share, abs=1e-9)
    theirs_by_component = {str(k): v for k, v in block_map.by_component().items()}
    for name, mine in by_component(weights).items():
        assert mine.energy == pytest.approx(theirs_by_component[name].energy, rel=1e-6)
