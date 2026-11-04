"""analyze_checkpoint: the facts of the header, with no weights read."""

from pathlib import Path

from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.io import read_header
from tests.synthetic import checkpoint_layout
from tests.unit.analyze_helpers import count_of, write_model


def test_header_facts_of_a_plain_28_block_checkpoint(tmp_path: Path) -> None:
    path = write_model(tmp_path / "model.safetensors", dtype="BF16")
    layout = checkpoint_layout(28)
    result = analyze_checkpoint(read_header(path), read_weights=False)
    assert result.file_name == "model.safetensors"
    assert result.size_bytes == path.stat().st_size
    assert result.tensor_count == len(layout)
    assert result.parameter_count == sum(count_of(s) for s in layout.values())
    assert (result.generation, result.block_count, result.variant, result.prefix) == (
        "anima-2b",
        28,
        None,
        "net.",
    )
    assert result.rejection is None and result.scan is None
    (bf16,) = result.dtypes
    assert (bf16.dtype, bf16.tensors, bf16.parameters) == (
        "BF16",
        len(layout),
        result.parameter_count,
    )
    assert not result.mixed_float_dtypes


def test_tensors_are_counted_by_group_with_the_main_blocks_together(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors")
    layout = checkpoint_layout(28)
    result = analyze_checkpoint(read_header(path), read_weights=False)
    by_group = {g.group: g for g in result.groups}
    blocks = {k: s for k, s in layout.items() if k.startswith("net.blocks.")}
    assert by_group["blocks"].tensors == len(blocks) == 28 * 20
    assert by_group["blocks"].parameters == sum(count_of(s) for s in blocks.values())
    adapter = {k: s for k, s in layout.items() if k.startswith("net.llm_adapter.")}
    assert by_group["llm_adapter"].tensors == len(adapter)
    assert sum(g.tensors for g in result.groups) == result.tensor_count
    assert sum(g.parameters for g in result.groups) == result.parameter_count


def test_a_tensor_with_no_dimensions_counts_as_one_parameter(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors", blocks=52, add={"anima_v2_connector.scale": ()})
    layout = checkpoint_layout(52)
    result = analyze_checkpoint(read_header(path), read_weights=False)
    assert result.rejection is None
    assert result.parameter_count == sum(count_of(s) for s in layout.values()) + 1
    group = next(g for g in result.groups if g.group == "anima_v2_connector")
    assert (group.tensors, group.parameters) == (1, 1)
