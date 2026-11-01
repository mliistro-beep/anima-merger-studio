"""The data model of a block map: cell keys, shares, derived views and invariants."""

import math
from pathlib import Path

import pytest

from anima_merger.core.blockmap import BlockMapError, CellKey, LoraBlockMap

PATH = Path("/x/lora.safetensors")


def build(
    energies: dict[CellKey, float],
    te: float = 0.0,
    te_modules: int = 0,
    *,
    rank_min: int = 4,
    rank_max: int = 4,
    epoch: int | None = None,
    dit_rank_max: int | None = None,
) -> LoraBlockMap:
    return LoraBlockMap.from_energies(
        PATH,
        "kohya",
        28,
        {key: (1, energy) for key, energy in energies.items()},
        text_encoder_modules=te_modules,
        text_encoder_energy=te,
        rank_min=rank_min,
        rank_max=rank_max,
        epoch=epoch,
        dit_rank_max=dit_rank_max,
    )


def test_cell_keys_are_main_or_extra_and_never_both() -> None:
    main, extra = CellKey.main(3, "mlp"), CellKey.of_group("llm_adapter")
    assert (main.block, main.component, main.group, main.is_extra) == (3, "mlp", None, False)
    assert (extra.block, extra.component, extra.group, extra.is_extra) == (
        None,
        None,
        "llm_adapter",
        True,
    )
    assert main != extra and len({main, extra, CellKey.main(3, "mlp")}) == 2
    assert main.label == "block 3 mlp" and extra.label == "llm_adapter"


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"block": 1},
        {"component": "mlp"},
        {"block": -1, "component": "mlp"},
        {"block": 1, "component": "mlp", "group": "g"},
        {"group": ""},
        {"group": "g", "block": 1},
    ],
)
def test_malformed_cell_keys_are_refused(args: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="cell"):
        CellKey(**args)  # type: ignore[arg-type]


def test_shares_are_energy_over_the_dit_total_and_sum_to_one() -> None:
    result = build(
        {CellKey.main(0, "mlp"): 1.0, CellKey.main(1, "mlp"): 2.0, CellKey.of_group("final"): 1.0}
    )
    shares = [cell.share for cell in result.cells.values()]
    assert shares == pytest.approx([0.25, 0.5, 0.25])
    assert math.isclose(sum(shares), 1.0, abs_tol=1e-12)
    assert result.dit_energy == pytest.approx(4.0) and result.dit_norm == pytest.approx(2.0)
    assert not result.is_null


def test_cell_norm_is_the_square_root_of_its_energy_and_order_is_kept() -> None:
    result = build({CellKey.main(2, "mlp"): 9.0, CellKey.main(0, "self_attn"): 16.0})
    assert [cell.norm for cell in result.cells.values()] == [3.0, 4.0]
    assert list(result.cells) == [CellKey.main(2, "mlp"), CellKey.main(0, "self_attn")]


def test_cells_are_read_only() -> None:
    result = build({CellKey.main(0, "mlp"): 1.0})
    with pytest.raises(TypeError):
        result.cells[CellKey.main(1, "mlp")] = result.cells[CellKey.main(0, "mlp")]  # type: ignore[index]


def test_by_block_and_by_component_sum_the_cells_and_cover_every_block() -> None:
    result = build(
        {
            CellKey.main(0, "mlp"): 1.0,
            CellKey.main(0, "self_attn"): 3.0,
            CellKey.main(27, "mlp"): 4.0,
            CellKey.of_group("llm_adapter"): 8.0,
        }
    )
    blocks = result.by_block()
    assert len(blocks) == 28
    assert blocks[0].energy == 4.0 and blocks[0].share == pytest.approx(0.25)
    assert blocks[27].energy == 4.0 and blocks[1].energy == 0.0 and blocks[1].share == 0.0
    assert blocks[0].norm == 2.0
    parts = result.by_component()
    assert list(parts) == ["self_attn", "cross_attn", "mlp", "adaln"]
    assert parts["mlp"].energy == 5.0 and parts["self_attn"].energy == 3.0
    assert parts["adaln"].energy == 0.0
    assert result.extra_share == pytest.approx(0.5)
    main_share = sum(b.share for b in blocks)
    assert main_share + result.extra_share == pytest.approx(1.0)


def test_a_null_map_has_all_shares_zero_and_no_division_by_zero() -> None:
    result = build({CellKey.main(0, "mlp"): 0.0, CellKey.of_group("x"): 0.0})
    assert result.is_null and result.dit_norm == 0.0
    assert all(cell.share == 0.0 for cell in result.cells.values())
    assert result.extra_share == 0.0
    assert all(b.share == 0.0 for b in result.by_block())


def test_an_empty_map_is_null() -> None:
    assert build({}).is_null


def test_the_text_encoder_is_apart_and_zero_when_absent() -> None:
    assert build({CellKey.main(0, "mlp"): 1.0}).text_encoder_norm == 0.0
    result = build({CellKey.main(0, "mlp"): 1.0}, te=25.0, te_modules=3)
    assert result.text_encoder_norm == 5.0 and result.text_encoder_modules == 3
    assert result.cells[CellKey.main(0, "mlp")].share == 1.0


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_bad_energies_are_refused(bad: float) -> None:
    with pytest.raises(BlockMapError, match="energy"):
        build({CellKey.main(0, "mlp"): bad})
    with pytest.raises(BlockMapError, match="energy"):
        build({CellKey.main(0, "mlp"): 1.0}, te=bad)


def test_a_block_past_the_end_is_refused() -> None:
    with pytest.raises(BlockMapError, match="block"):
        build({CellKey.main(28, "mlp"): 1.0})


def test_a_block_count_below_one_is_refused() -> None:
    with pytest.raises(BlockMapError, match="block"):
        LoraBlockMap.from_energies(
            PATH,
            "peft",
            0,
            {},
            text_encoder_modules=0,
            text_encoder_energy=0,
            rank_min=1,
            rank_max=1,
        )


def test_inconsistent_shares_are_refused() -> None:
    good = build({CellKey.main(0, "mlp"): 1.0, CellKey.main(1, "mlp"): 1.0})
    cells = dict(good.cells)
    key = CellKey.main(0, "mlp")
    cells[key] = type(cells[key])(key, 1, 1.0, 0.9)
    with pytest.raises(BlockMapError, match="share"):
        LoraBlockMap(PATH, "kohya", 28, cells, 0, 0.0, 4, 4)


def test_a_cell_stored_under_another_key_is_refused() -> None:
    good = build({CellKey.main(0, "mlp"): 1.0})
    with pytest.raises(BlockMapError, match="key"):
        LoraBlockMap(
            PATH,
            "kohya",
            28,
            {CellKey.main(1, "mlp"): good.cells[CellKey.main(0, "mlp")]},
            0,
            0.0,
            4,
            4,
        )


def test_ranks_and_epoch_are_kept() -> None:
    result = build({CellKey.main(0, "mlp"): 1.0}, rank_min=2, rank_max=16, epoch=7)
    assert (result.rank_min, result.rank_max, result.epoch) == (2, 16, 7)
    assert build({CellKey.main(0, "mlp"): 1.0}).epoch is None


@pytest.mark.parametrize("ranks", [(0, 4), (-1, 4), (5, 4), (4, 0)])
def test_ranks_must_be_positive_and_ordered(ranks: tuple[int, int]) -> None:
    with pytest.raises(BlockMapError, match="rank"):
        build({CellKey.main(0, "mlp"): 1.0}, rank_min=ranks[0], rank_max=ranks[1])


def test_a_negative_epoch_is_refused() -> None:
    with pytest.raises(BlockMapError, match="epoch"):
        build({CellKey.main(0, "mlp"): 1.0}, epoch=-1)


def test_which_parts_a_lora_has() -> None:
    plain = build({CellKey.main(0, "mlp"): 1.0})
    assert (plain.has_adaln, plain.has_extra_modules, plain.has_text_encoder) == (False,) * 3
    full = build(
        {CellKey.main(0, "adaln"): 0.0, CellKey.of_group("final_layer"): 1.0}, te=1.0, te_modules=2
    )
    assert (full.has_adaln, full.has_extra_modules, full.has_text_encoder) == (True,) * 3


def test_the_dit_rank_is_optional_and_never_above_the_file_rank() -> None:
    assert build({CellKey.main(0, "mlp"): 1.0}).dit_rank_max is None
    result = build({CellKey.main(0, "mlp"): 1.0}, rank_min=2, rank_max=64, dit_rank_max=16)
    assert result.dit_rank_max == 16 and result.rank_max == 64
    for bad in (0, 65):
        with pytest.raises(BlockMapError, match="dit_rank_max"):
            build({CellKey.main(0, "mlp"): 1.0}, rank_min=2, rank_max=64, dit_rank_max=bad)
