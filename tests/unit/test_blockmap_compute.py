"""lora_block_map: where the update of a LoRA concentrates, on tiny files with known values."""

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import build_profile, lora_generation
from anima_merger.core.blockmap import (
    BlockMapError,
    CellKey,
    InvalidFactors,
    LoraBlockMap,
    lora_block_map,
)
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import TensorReadError, open_tensors
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_format import ParsedLora, parse_lora
from tests.synthetic import TINY_DIMS, LoraFormat, lora_modules, write_lora
from tests.unit.blockmap_helpers import MLP, find_module, module_energy, write_const_lora
from tests.unit.lora_helpers import altered

NAME = "lora.safetensors"


def map_of(path: Path, **kwargs: object) -> LoraBlockMap:
    header = read_header(path)
    parsed = parse_lora(header, build_profile(lora_generation()))
    return lora_block_map(header, parsed, **kwargs)  # type: ignore[arg-type]


def test_a_single_active_module_holds_the_whole_update(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5})
    result = map_of(path)
    key = CellKey.main(5, "mlp")
    expected = module_energy(find_module(MLP), 0.5)
    assert result.cells[key].energy == pytest.approx(expected, rel=1e-9)
    assert result.cells[key].share == pytest.approx(1.0)
    assert sum(c.share for k, c in result.cells.items() if k != key) == 0.0
    assert sum(c.share for c in result.cells.values()) == pytest.approx(1.0, abs=1e-12)
    assert result.dit_norm == pytest.approx(math.sqrt(expected), rel=1e-9)
    assert result.block_count == 28 and result.file_format == "kohya" and result.path == path
    assert not result.is_null


def test_cells_sum_their_modules_and_norms_are_roots_of_the_energy_sums(tmp_path: Path) -> None:
    fills = {MLP: 0.5, "blocks.5.mlp.layer2": 1.0, "blocks.2.self_attn.q_proj": 0.5}
    result = map_of(write_const_lora(tmp_path / NAME, fills))
    mlp = module_energy(find_module(MLP), 0.5) + module_energy(
        find_module("blocks.5.mlp.layer2"), 1.0
    )
    attn = module_energy(find_module("blocks.2.self_attn.q_proj"), 0.5)
    cell = result.cells[CellKey.main(5, "mlp")]
    assert cell.modules == 2 and cell.energy == pytest.approx(mlp, rel=1e-9)
    assert cell.norm == pytest.approx(math.sqrt(mlp), rel=1e-9)
    assert cell.share == pytest.approx(mlp / (mlp + attn), rel=1e-9)
    assert result.by_block()[5].energy == pytest.approx(mlp, rel=1e-9)
    assert result.by_block()[2].energy == pytest.approx(attn, rel=1e-9)
    assert result.by_component()["mlp"].energy == pytest.approx(mlp, rel=1e-9)
    assert result.by_component()["self_attn"].share == pytest.approx(attn / (mlp + attn))
    assert sum(b.share for b in result.by_block()) == pytest.approx(1.0, abs=1e-12)
    assert sum(c.share for c in result.by_component().values()) == pytest.approx(1.0, abs=1e-12)


def test_cells_come_in_layout_order(tmp_path: Path) -> None:
    result = map_of(write_const_lora(tmp_path / NAME, {MLP: 0.5}))
    keys = list(result.cells)
    assert keys[0] == CellKey.main(0, "self_attn")
    assert keys.index(CellKey.main(0, "mlp")) < keys.index(CellKey.main(1, "self_attn"))
    assert len(keys) == 28 * 3


def test_an_all_zero_lora_is_null(tmp_path: Path) -> None:
    result = map_of(write_const_lora(tmp_path / NAME))
    assert result.is_null and result.dit_energy == 0.0
    assert all(c.share == 0.0 for c in result.cells.values())


def test_doubling_alpha_doubles_the_norm(tmp_path: Path) -> None:
    low = map_of(write_const_lora(tmp_path / "a.safetensors", {MLP: 0.5}, alpha=1.0))
    high = map_of(write_const_lora(tmp_path / "b.safetensors", {MLP: 0.5}, alpha=2.0))
    assert high.dit_norm == pytest.approx(2 * low.dit_norm, rel=1e-9)
    assert low.dit_energy == pytest.approx(module_energy(find_module(MLP), 0.5, alpha=1.0))


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_the_format_does_not_change_the_map(tmp_path: Path, fmt: LoraFormat) -> None:
    fills = {MLP: 0.5, "blocks.7.cross_attn.k_proj": 1.0}
    kohya = map_of(write_const_lora(tmp_path / "k.safetensors", fills, fmt="kohya"))
    other = map_of(write_const_lora(tmp_path / "o.safetensors", fills, fmt=fmt))
    assert other.file_format == fmt
    assert list(other.cells) == list(kohya.cells)
    for key, cell in kohya.cells.items():
        assert other.cells[key].energy == pytest.approx(cell.energy, rel=1e-12)


def test_adaln_modules_land_in_the_adaln_component(tmp_path: Path) -> None:
    fills = {"blocks.1.adaln_modulation_mlp.2": 0.5}
    result = map_of(write_const_lora(tmp_path / NAME, fills, modules="with_adaln"))
    assert result.cells[CellKey.main(1, "adaln")].share == pytest.approx(1.0)
    assert result.by_component()["adaln"].share == pytest.approx(1.0)


def test_modules_outside_the_main_blocks_have_their_own_cells_in_the_shares(
    tmp_path: Path,
) -> None:
    extra = "llm_adapter.blocks.0.self_attn.q_proj"
    t = TINY_DIMS.text
    result = map_of(
        write_const_lora(tmp_path / NAME, {MLP: 0.5, extra: 0.5}, extras={extra: (t, t)})
    )
    mlp = module_energy(find_module(MLP), 0.5)
    adapter = (1 * 2 * 0.25) ** 2 * t * t
    cell = result.cells[CellKey.of_group("llm_adapter")]
    assert cell.energy == pytest.approx(adapter, rel=1e-9)
    assert cell.share == pytest.approx(adapter / (adapter + mlp))
    assert result.dit_energy == pytest.approx(adapter + mlp, rel=1e-9)
    assert result.extra_share == pytest.approx(cell.share)
    assert sum(c.share for c in result.cells.values()) == pytest.approx(1.0, abs=1e-12)


def test_the_text_encoder_has_its_own_norm_outside_the_shares(tmp_path: Path) -> None:
    te = "layers.0.mlp.up_proj"
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5, te: 0.5}, text_encoder=True)
    result = map_of(path)
    mod = next(m for m in lora_modules(28, text_encoder=True) if m.path == te)
    assert result.text_encoder_norm == pytest.approx(math.sqrt(module_energy(mod, 0.5)), rel=1e-9)
    assert result.text_encoder_modules == 196
    assert result.cells[CellKey.main(5, "mlp")].share == pytest.approx(1.0)
    assert result.dit_energy == pytest.approx(module_energy(find_module(MLP), 0.5), rel=1e-9)


def test_no_text_encoder_means_a_zero_norm(tmp_path: Path) -> None:
    result = map_of(write_const_lora(tmp_path / NAME, {MLP: 0.5}))
    assert result.text_encoder_norm == 0.0 and result.text_encoder_modules == 0


def test_progress_counts_every_module_and_cancel_is_asked_before_each(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5}, text_encoder=True)
    calls: list[tuple[int, int]] = []
    asked: list[int] = []

    def cancel() -> bool:
        asked.append(1)
        return False

    map_of(path, progress=lambda d, t: calls.append((d, t)), cancel=cancel)
    total = 28 * 16 - 28 * 6 + 196
    assert calls[0] == (1, total) and calls[-1] == (total, total) and len(calls) == total
    assert len(asked) == total


def test_cancelling_in_the_middle_of_a_file_raises_cancelled(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5})
    done: list[int] = []
    with pytest.raises(Cancelled):
        map_of(path, progress=lambda d, t: done.append(d), cancel=lambda: len(done) == 10)
    assert done[-1] == 10


def test_a_nan_in_a_tensor_is_a_tensor_read_error(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5}, nan_in=MLP)
    with pytest.raises(TensorReadError, match="NaN"):
        map_of(path)


def test_a_parsed_lora_of_another_file_is_refused(tmp_path: Path) -> None:
    one = write_const_lora(tmp_path / "a.safetensors", {MLP: 0.5})
    other = write_const_lora(tmp_path / "b.safetensors", {MLP: 0.5})
    parsed: ParsedLora = parse_lora(read_header(one), build_profile(lora_generation()))
    with pytest.raises(BlockMapError, match="other file"):
        lora_block_map(read_header(other), parsed)


def test_matrices_that_do_not_fit_name_the_file_and_the_module(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5})
    parsed = parse_lora(read_header(path), build_profile(lora_generation()))
    swapped = dataclasses.replace(parsed.modules[0], up_key=parsed.modules[0].down_key)
    bad = dataclasses.replace(parsed, modules=(swapped, *parsed.modules[1:]))
    with pytest.raises(InvalidFactors, match=r"blocks\.0\.self_attn\.q_proj.*rank") as caught:
        lora_block_map(read_header(path), bad)
    assert str(path) in str(caught.value)


def test_a_block_module_without_a_component_is_refused(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5})
    parsed = parse_lora(read_header(path), build_profile(lora_generation()))
    first = parsed.modules[0]
    target = dataclasses.replace(first.target, component=None)
    bad = dataclasses.replace(
        parsed, modules=(dataclasses.replace(first, target=target), *parsed.modules[1:])
    )
    with pytest.raises(BlockMapError, match="no component"):
        lora_block_map(read_header(path), bad)


def test_ranks_come_from_every_module_text_encoder_included(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5}, rank=8, text_encoder=True)
    result = map_of(path)
    assert (result.rank_min, result.rank_max) == (8, 8)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("5", 5), ("0", 0), (" 12 ", 12), ("-1", None), ("3.5", None), ("abc", None), ("", None)],
)
def test_epoch_is_read_from_metadata_and_never_raises(
    tmp_path: Path, value: str, expected: int | None
) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5}, metadata={"ss_epoch": value})
    assert map_of(path).epoch == expected


def test_epoch_is_none_without_metadata(tmp_path: Path) -> None:
    assert map_of(write_const_lora(tmp_path / NAME, {MLP: 0.5})).epoch is None


def test_an_absurdly_long_epoch_text_is_none(tmp_path: Path) -> None:
    path = write_const_lora(tmp_path / NAME, {MLP: 0.5}, metadata={"ss_epoch": "9" * 5000})
    assert map_of(path).epoch is None


def test_the_dit_rank_leaves_out_the_text_encoder_rank(tmp_path: Path) -> None:
    def widen_text_encoder(shapes: dict[str, tuple[int, ...]]) -> None:
        for key, shape in shapes.items():
            if key.startswith("lora_te_") and key.endswith(".lora_down.weight"):
                shapes[key] = (64, shape[1])
            elif key.startswith("lora_te_") and key.endswith(".lora_up.weight"):
                shapes[key] = (shape[0], 64)

    header = altered(tmp_path, widen_text_encoder, rank=16, text_encoder=True)
    result = lora_block_map(header, parse_lora(header, build_profile(lora_generation())))
    assert result.text_encoder_modules > 0
    assert (result.rank_min, result.rank_max) == (16, 64)  # the whole file, as before
    assert result.dit_rank_max == 16


def test_a_lora_with_only_text_encoder_modules_still_works(tmp_path: Path) -> None:
    def keep_text_encoder_only(shapes: dict[str, tuple[int, ...]]) -> None:
        for key in [k for k in shapes if not k.startswith("lora_te_")]:
            del shapes[key]

    header = altered(tmp_path, keep_text_encoder_only, rank=8, text_encoder=True)
    result = lora_block_map(header, parse_lora(header, build_profile(lora_generation())))
    assert result.cells == {} and result.is_null
    assert (result.rank_min, result.rank_max, result.dit_rank_max) == (8, 8, None)


def test_the_energy_matches_the_full_matrix_product_of_non_constant_matrices(
    tmp_path: Path,
) -> None:
    path = write_lora(
        tmp_path / NAME, blocks=28, rank=4, alpha=2, dtype="F32", values="random", seed=7
    )
    header = read_header(path)
    parsed = parse_lora(header, build_profile(lora_generation()))
    result = lora_block_map(header, parsed)
    expected: dict[CellKey, float] = {}
    with open_tensors(header) as reader:
        for module in parsed.modules:
            down = reader.read(module.down_key).to(torch.float64)
            up = reader.read(module.up_key).to(torch.float64)
            assert not torch.all(down == down[0, 0])  # the values really vary
            delta = (2 / 4) * (up @ down)  # the full out x in update at strength 1
            key = CellKey.main(module.target.block, module.target.component)  # type: ignore[arg-type]
            expected[key] = expected.get(key, 0.0) + float((delta * delta).sum())
    assert set(result.cells) == set(expected)
    for key, energy in expected.items():
        assert result.cells[key].energy == pytest.approx(energy, rel=1e-9)
