"""analyze_lora, weights part: the size of the update of each module, measured on the tensors."""

import math
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from anima_merger.core.arch import build_profile, lora_generation
from anima_merger.core.blockmap import lora_block_map
from anima_merger.core.io import read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_types import CellRow, LoraAnalysis
from anima_merger.core.lora_analysis_weights import effective_ranks
from anima_merger.core.lora_format import parse_lora
from tests.synthetic import write_lora
from tests.unit.conversion_helpers import poke_f32
from tests.unit.lora_analysis_helpers import (
    ADALN_MODULE,
    BLOCK_MODULE,
    EXTRAS,
    dense_norm,
    effective_rank,
    module_keys,
    random_factors,
    spectrum_factors,
    write_factors,
)
from tests.unit.lora_merge_helpers import dense_updates

NAME = "lora.safetensors"
LLM = "llm_adapter.blocks.0.self_attn.q_proj"
TE = "layers.0.self_attn.q_proj"


def run(path: Path, **kwargs: object) -> LoraAnalysis:
    return analyze_lora(read_header(path), **kwargs)  # type: ignore[arg-type]


def measured(analysis: LoraAnalysis, module: str):  # type: ignore[no-untyped-def]
    row = next((r for r in analysis.modules if r.module.endswith(module)), None)
    assert row is not None, module
    return row


def test_the_norm_without_the_full_matrix_equals_the_full_matrix_norm(tmp_path: Path) -> None:
    factors = {}
    for seed, (path, alpha) in enumerate(
        [(BLOCK_MODULE, 4.0), (ADALN_MODULE, 1.5), ("blocks.0.mlp.layer1", None), (LLM, 8.0)]
    ):
        down, up = random_factors(path, 4, seed)
        factors[path] = (down, up, alpha)
    analysis = run(write_factors(tmp_path / NAME, factors))
    for path, (down, up, alpha) in factors.items():
        row = measured(analysis, path)
        want = dense_norm(down, up, alpha)
        assert row.norm == pytest.approx(want, rel=1e-6)
        assert row.energy == pytest.approx(want**2, rel=1e-6)
        assert row.problem is None


def test_a_peft_module_has_scale_one(tmp_path: Path) -> None:
    down, up = random_factors(BLOCK_MODULE, 4, 1)
    analysis = run(write_factors(tmp_path / NAME, {BLOCK_MODULE: (down, up, None)}, fmt="peft"))
    assert measured(analysis, BLOCK_MODULE).norm == pytest.approx(
        dense_norm(down, up, None), rel=1e-6
    )


class _BiggestTensor(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """Records the largest number of elements any torch operation produced."""

    biggest = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        result = func(*args, **(kwargs or {}))
        for item in result if isinstance(result, tuple | list) else (result,):
            if isinstance(item, torch.Tensor):
                self.biggest = max(self.biggest, item.numel())
        return result


def test_the_update_matrix_is_never_built(tmp_path: Path) -> None:
    width = 20_000  # the update would have 4e8 elements, 1.6 GB in float32
    path = tmp_path / NAME
    down = torch.full((2, width), 0.01)
    up = torch.full((width, 2), 0.02)
    from tests.st_files import write_safetensors
    from tests.unit.lora_extract_helpers import encode

    stem = "lora_unet_blocks_0_self_attn_q_proj"
    write_safetensors(
        path,
        {
            f"{stem}.lora_down.weight": ("F32", (2, width)),
            f"{stem}.lora_up.weight": ("F32", (width, 2)),
        },
        data={
            f"{stem}.lora_down.weight": encode(down, "F32"),
            f"{stem}.lora_up.weight": encode(up, "F32"),
        },
    )
    header = read_header(path)
    with _BiggestTensor() as spy:  # type: ignore[no-untyped-call]
        analysis = analyze_lora(header)
    assert spy.biggest < 10 * width * 2 * 2
    # every element of up @ down is 2 * 0.02 * 0.01 = 4e-4, so the norm is 4e-4 * width
    assert measured(analysis, "blocks.0.self_attn.q_proj").norm == pytest.approx(
        4e-4 * width, rel=1e-5
    )


def _block_oracle(path: str) -> tuple[int, str] | None:
    parts = path.split(".")
    if parts[0] != "blocks":
        return None
    name = parts[2]
    return int(parts[1]), "adaln" if name.startswith("adaln") else name


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_the_cells_hold_the_energy_of_their_modules_for_every_generation(
    tmp_path: Path, blocks: int
) -> None:
    path = write_lora(
        tmp_path / NAME, blocks=blocks, modules="with_adaln", values="random", dtype="F32", seed=3
    )
    analysis = run(path)
    assert analysis.weights is not None and analysis.weights.block_count == blocks
    expected: dict[tuple[int, str], float] = {}
    for module, update in dense_updates(path, blocks).items():
        key = _block_oracle(module)
        assert key is not None
        expected[key] = expected.get(key, 0.0) + float(update.square().sum())
    cells = {(c.block, c.component): c for c in analysis.weights.cells}
    assert set(cells) == set(expected)
    for key, energy in expected.items():
        assert cells[key].energy == pytest.approx(energy, rel=1e-6)
        assert cells[key].modules >= 1 and cells[key].target_group is None
    assert max(b for b, _ in cells if b is not None) == blocks - 1
    assert math.fsum(c.share for c in analysis.weights.cells) == pytest.approx(1.0, abs=1e-12)
    assert analysis.weights.dit_modules == blocks * 16


def _same_as_the_block_map(analysis: LoraAnalysis, path: Path) -> None:
    header = read_header(path)
    block_map = lora_block_map(header, parse_lora(header, build_profile(lora_generation())))
    assert analysis.weights is not None
    cells = {(c.block, c.component, c.target_group): c for c in analysis.weights.cells}
    assert len(cells) == len(block_map.cells) > 0
    for key, cell in block_map.cells.items():
        mine: CellRow | None = cells.get((key.block, key.component, key.group))
        assert mine is not None, key
        assert mine.energy == pytest.approx(cell.energy, rel=1e-6)
        assert mine.norm == pytest.approx(cell.norm, rel=1e-6)
        assert mine.modules == cell.modules
        assert mine.share == pytest.approx(cell.share, abs=1e-9)
    assert analysis.weights.dit_energy == pytest.approx(block_map.dit_energy, rel=1e-6)
    assert analysis.weights.dit_norm == pytest.approx(block_map.dit_norm, rel=1e-6)
    assert analysis.weights.text_encoder.modules == block_map.text_encoder_modules
    assert analysis.weights.text_encoder.energy == pytest.approx(
        block_map.text_encoder_energy, rel=1e-6
    )


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_on_28_blocks_the_cells_equal_the_block_map(tmp_path: Path, fmt: str) -> None:
    path = write_lora(
        tmp_path / NAME,
        blocks=28,
        fmt=fmt,  # type: ignore[arg-type]
        modules="with_adaln",
        text_encoder=fmt == "kohya",
        values="random",
        dtype="F32",
        alpha=1.0,
        seed=5,
    )
    analysis = run(path)
    _same_as_the_block_map(analysis, path)


def test_the_cells_outside_the_main_blocks_equal_the_block_map_too(tmp_path: Path) -> None:
    factors = {
        path: (*random_factors(path, 3, seed), 2.0)
        for seed, path in enumerate([BLOCK_MODULE, ADALN_MODULE, *EXTRAS, TE])
    }
    path = write_factors(tmp_path / NAME, factors)
    analysis = run(path)
    _same_as_the_block_map(analysis, path)
    assert analysis.weights is not None
    groups = {c.target_group for c in analysis.weights.cells if c.target_group}
    assert groups == {"llm_adapter", "x_embedder", "final_layer"}
    llm_cell = next(c for c in analysis.weights.cells if c.target_group == "llm_adapter")
    assert llm_cell.modules == 2 and (llm_cell.block, llm_cell.component) == (None, None)


def test_the_text_encoder_is_kept_apart_from_the_dit_totals(tmp_path: Path) -> None:
    factors = {
        BLOCK_MODULE: (*random_factors(BLOCK_MODULE, 2, 1), 2.0),
        TE: (*random_factors(TE, 2, 2), 2.0),
        "layers.1.mlp.up_proj": (*random_factors("layers.1.mlp.up_proj", 2, 3), 2.0),
    }
    analysis = run(write_factors(tmp_path / NAME, factors))
    weights = analysis.weights
    assert weights is not None
    te_norms = [
        dense_norm(*random_factors(TE, 2, 2), 2.0),
        dense_norm(*random_factors("layers.1.mlp.up_proj", 2, 3), 2.0),
    ]
    assert weights.text_encoder.modules == 2
    assert weights.text_encoder.norm == pytest.approx(
        math.sqrt(sum(n * n for n in te_norms)), rel=1e-6
    )
    assert weights.dit_modules == 1
    assert weights.dit_norm == pytest.approx(
        dense_norm(*random_factors(BLOCK_MODULE, 2, 1), 2.0), rel=1e-6
    )
    assert len(weights.cells) == 1 and weights.cells[0].share == pytest.approx(1.0)
    assert measured(analysis, TE).group == "text_encoder"
    assert measured(analysis, TE).norm == pytest.approx(te_norms[0], rel=1e-6)


@pytest.mark.parametrize(
    "singular_values",
    [
        [10.0, 1.0, 1.0, 1.0],
        [3.0, 2.0, 1.0],
        [4.0, 3.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05],
        [1.0] * 8,
        [1.0],
    ],
)
def test_the_effective_rank_follows_the_singular_values(
    tmp_path: Path, singular_values: list[float]
) -> None:
    down, up = spectrum_factors(singular_values, 8, 8, seed=len(singular_values))
    path = write_factors(tmp_path / NAME, {BLOCK_MODULE: (down, up, float(len(singular_values)))})
    row = measured(run(path), BLOCK_MODULE)
    assert row.effective_rank_90 == effective_rank(down, up, 0.90)
    assert row.effective_rank_95 == effective_rank(down, up, 0.95)
    assert row.effective_rank_90 is not None and row.effective_rank_95 is not None
    assert row.effective_rank_90 <= row.effective_rank_95 <= len(singular_values)


def test_known_spectra_give_known_effective_ranks(tmp_path: Path) -> None:
    cases = {
        "blocks.0.self_attn.q_proj": ([10.0, 1.0, 1.0, 1.0], 1, 1),  # 100 of 103
        "blocks.1.self_attn.q_proj": ([3.0, 2.0, 1.0], 2, 3),  # 13/14 = 0.93 of the energy
        "blocks.2.self_attn.q_proj": ([1.0] * 10, 9, 10),
    }
    factors = {}
    for seed, (path, (values, _, _)) in enumerate(cases.items()):
        out_dim, in_dim = 12, 12
        down, up = spectrum_factors(values, out_dim, in_dim, seed)
        factors[path] = (down, up, float(len(values)))
    analysis = run(write_factors(tmp_path / NAME, factors))
    for path, (_, rank90, rank95) in cases.items():
        row = measured(analysis, path)
        assert (row.effective_rank_90, row.effective_rank_95) == (rank90, rank95), path


def test_the_effective_rank_does_not_depend_on_the_alpha_but_the_norm_does(tmp_path: Path) -> None:
    down, up = spectrum_factors([4.0, 2.0, 1.0, 0.5], 8, 8, seed=9)
    low = run(write_factors(tmp_path / "a.safetensors", {BLOCK_MODULE: (down, up, 2.0)}))
    high = run(write_factors(tmp_path / "b.safetensors", {BLOCK_MODULE: (down, up, 6.0)}))
    a, b = measured(low, BLOCK_MODULE), measured(high, BLOCK_MODULE)
    assert (a.effective_rank_90, a.effective_rank_95) == (b.effective_rank_90, b.effective_rank_95)
    assert a.norm is not None and b.norm == pytest.approx(3 * a.norm, rel=1e-6)
    assert a.energy is not None and b.energy == pytest.approx(9 * a.energy, rel=1e-6)


def test_modules_with_no_or_almost_no_update_are_listed(tmp_path: Path) -> None:
    big_down, big_up = random_factors("blocks.0.self_attn.q_proj", 4, 1)
    zero_up = torch.zeros_like(random_factors("blocks.1.self_attn.q_proj", 4, 2)[1])
    down2 = random_factors("blocks.1.self_attn.q_proj", 4, 2)[0]
    tiny_down, tiny_up = random_factors("blocks.2.self_attn.q_proj", 4, 3, scale=1e-8)
    near_down, near_up = random_factors("blocks.3.self_attn.q_proj", 4, 4, scale=0.3 * 1e-1)
    factors = {
        "blocks.0.self_attn.q_proj": (big_down, big_up, 4.0),
        "blocks.1.self_attn.q_proj": (down2, zero_up, 4.0),
        "blocks.2.self_attn.q_proj": (tiny_down, tiny_up, 4.0),
        "blocks.3.self_attn.q_proj": (near_down, near_up, 4.0),
    }
    analysis = run(write_factors(tmp_path / NAME, factors))
    weights = analysis.weights
    assert weights is not None
    biggest = max((r.norm for r in analysis.modules if r.norm is not None), default=-1.0)
    assert weights.max_module_norm == pytest.approx(biggest)
    assert weights.near_zero_threshold == pytest.approx(1e-6 * biggest)
    assert weights.zero_modules == 1
    assert weights.negligible.total == 2
    assert weights.negligible.shown == ("blocks.1.self_attn.q_proj", "blocks.2.self_attn.q_proj")
    zero = measured(analysis, "blocks.1.self_attn.q_proj")
    assert (zero.norm, zero.energy, zero.effective_rank_90, zero.effective_rank_95) == (
        0.0,
        0.0,
        0,
        0,
    )
    near = measured(analysis, "blocks.3.self_attn.q_proj")
    assert near.norm is not None and near.norm > weights.near_zero_threshold


def test_a_module_with_alpha_zero_has_no_update(tmp_path: Path) -> None:
    down, up = random_factors(BLOCK_MODULE, 4, 1)
    other = random_factors("blocks.4.mlp.layer1", 4, 2)
    factors = {BLOCK_MODULE: (down, up, 0.0), "blocks.4.mlp.layer1": (*other, 4.0)}
    analysis = run(write_factors(tmp_path / NAME, factors))
    row = measured(analysis, BLOCK_MODULE)
    assert (row.scale, row.norm, row.effective_rank_95) == (0.0, 0.0, 0)
    assert analysis.weights is not None and analysis.weights.zero_modules == 1


def test_a_lora_that_is_all_zero_is_reported_as_such(tmp_path: Path) -> None:
    down, _ = random_factors(BLOCK_MODULE, 2, 1)
    up = torch.zeros(8, 2)
    analysis = run(write_factors(tmp_path / NAME, {BLOCK_MODULE: (down, up, 2.0)}))
    weights = analysis.weights
    assert weights is not None
    assert (weights.dit_energy, weights.dit_norm, weights.max_module_norm) == (0.0, 0.0, 0.0)
    assert weights.zero_modules == 1 and weights.negligible.total == 1
    assert [c.share for c in weights.cells] == [0.0]


def test_progress_and_cancel_are_called_for_each_module(tmp_path: Path) -> None:
    paths = ["blocks.0.self_attn.q_proj", "blocks.1.self_attn.q_proj", TE]
    factors = {p: (*random_factors(p, 2, n), 2.0) for n, p in enumerate(paths)}
    path = write_factors(tmp_path / NAME, factors)
    seen: list[tuple[int, int]] = []
    asked: list[int] = []

    def cancel() -> bool:
        asked.append(1)
        return False

    run(path, progress=lambda done, total: seen.append((done, total)), cancel=cancel)
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert len(asked) == 3


def test_cancelling_stops_the_weights_part(tmp_path: Path) -> None:
    paths = ["blocks.0.self_attn.q_proj", "blocks.1.self_attn.q_proj", "blocks.2.self_attn.q_proj"]
    factors = {p: (*random_factors(p, 2, n), 2.0) for n, p in enumerate(paths)}
    path = write_factors(tmp_path / NAME, factors)
    seen: list[int] = []
    with pytest.raises(Cancelled):
        run(path, progress=lambda done, total: seen.append(done), cancel=lambda: len(seen) >= 1)
    assert seen == [1]


def test_cancel_is_not_asked_when_the_weights_are_not_read(tmp_path: Path) -> None:
    path = write_factors(
        tmp_path / NAME, {BLOCK_MODULE: (*random_factors(BLOCK_MODULE, 2, 1), 2.0)}
    )
    analysis = run(
        path, read_weights=False, cancel=lambda: True, progress=lambda *_: pytest.fail("progress")
    )
    assert analysis.weights is None
    assert all(r.norm is None and r.energy is None for r in analysis.modules)


def test_not_reading_the_weights_never_opens_the_tensor_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_lora(tmp_path / NAME, blocks=2, values="random", dtype="F32")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("tensor data was opened")

    monkeypatch.setattr("anima_merger.core.io_tensor_data.open_tensors", forbidden)
    monkeypatch.setattr("anima_merger.core.io_tensor_data.TensorReader.read", forbidden)
    monkeypatch.setattr("anima_merger.core.io_tensor_data.TensorReader.read_raw", forbidden)
    analysis = run(path, read_weights=False)
    assert analysis.weights is None and analysis.modules
    with pytest.raises(AssertionError, match="tensor data was opened"):
        run(path, read_weights=True)


def test_a_module_with_a_nan_is_a_result_and_the_others_are_measured(tmp_path: Path) -> None:
    paths = ["blocks.0.self_attn.q_proj", "blocks.1.self_attn.q_proj"]
    factors = {p: (*random_factors(p, 2, n), 2.0) for n, p in enumerate(paths)}
    path = write_factors(tmp_path / NAME, factors)
    poke_f32(path, module_keys(paths[0], "kohya")[0], 3, float("nan"))
    analysis = run(path)
    bad, good = measured(analysis, paths[0]), measured(analysis, paths[1])
    assert bad.norm is None and bad.energy is None and bad.effective_rank_90 is None
    assert bad.problem is not None and "NaN" in bad.problem
    assert good.norm is not None and good.problem is None
    weights = analysis.weights
    assert weights is not None
    assert weights.unreadable.total == 1 and weights.unreadable.shown == (paths[0],)
    assert weights.dit_modules == 1 and weights.dit_norm == pytest.approx(good.norm)


def test_a_file_that_changed_after_its_header_raises_instead_of_guessing(tmp_path: Path) -> None:
    from anima_merger.core.io_tensor import FileChanged

    path = write_factors(
        tmp_path / NAME, {BLOCK_MODULE: (*random_factors(BLOCK_MODULE, 2, 1), 2.0)}
    )
    header = read_header(path)
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises((FileChanged, OSError)):
        analyze_lora(header)


def test_the_rows_keep_the_order_and_the_header_facts(tmp_path: Path) -> None:
    path = write_lora(tmp_path / NAME, blocks=2, values="random", dtype="F32", rank=3)
    with_weights = run(path)
    without = run(path, read_weights=False)
    assert [r.module for r in with_weights.modules] == [r.module for r in without.modules]
    for a, b in zip(with_weights.modules, without.modules, strict=True):
        assert (a.rank, a.alpha, a.scale, a.group, a.block) == (
            b.rank,
            b.alpha,
            b.scale,
            b.group,
            b.block,
        )
        assert a.norm is not None and a.energy == pytest.approx(a.norm**2, rel=1e-9)
        assert a.effective_rank_90 is not None and a.effective_rank_95 is not None
        assert 1 <= a.effective_rank_90 <= a.effective_rank_95 <= 3
    assert with_weights.groups == without.groups and with_weights.ranks == without.ranks


def test_no_singular_values_or_all_zero_ones_hold_no_effective_rank() -> None:
    assert effective_ranks(torch.zeros(3)) == (0, 0)
    assert effective_ranks(torch.zeros(0)) == (0, 0)


def test_the_effective_ranks_are_taken_from_the_squares_of_the_singular_values() -> None:
    assert effective_ranks(torch.tensor([3.0, 2.0, 1.0])) == (2, 3)
    assert effective_ranks(torch.tensor([1.0, 1.0, 1.0, 1.0])) == (4, 4)


def _huge_factors(value: float) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(4)
    down = value * torch.rand(4, 8, generator=generator).add(0.5)
    up = value * torch.rand(8, 4, generator=generator).add(0.5)
    return down.clamp(max=3.0e38), up.clamp(max=3.0e38)


def test_finite_factors_near_the_float32_limit_are_measured_not_fatal(tmp_path: Path) -> None:
    down, up = _huge_factors(2.0e38)
    other = random_factors("blocks.1.self_attn.q_proj", 2, 2)
    factors = {BLOCK_MODULE: (down, up, 4.0), "blocks.1.self_attn.q_proj": (*other, 2.0)}
    analysis = run(write_factors(tmp_path / NAME, factors))
    huge = measured(analysis, BLOCK_MODULE)
    assert huge.problem is None
    assert huge.norm == pytest.approx(dense_norm(down, up, 4.0), rel=1e-6)
    assert huge.effective_rank_90 == effective_rank(down, up, 0.90)
    assert measured(analysis, "blocks.1.self_attn.q_proj").problem is None


@pytest.mark.parametrize("error", [RuntimeError("boom"), OverflowError("x"), ValueError("y")])
def test_a_module_whose_spectrum_fails_keeps_its_norm_and_gets_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    from anima_merger.core.lora_analysis_weights import TOO_LARGE_PROBLEM

    paths = ["blocks.0.self_attn.q_proj", "blocks.1.self_attn.q_proj"]
    factors = {p: (*random_factors(p, 2, n), 2.0) for n, p in enumerate(paths)}
    path = write_factors(tmp_path / NAME, factors)

    def failing(*args: object, **kwargs: object) -> torch.Tensor:
        raise error

    monkeypatch.setattr("anima_merger.core.lora_analysis_weights.core_singular_values", failing)
    analysis = run(path)
    row = measured(analysis, paths[0])
    assert row.problem == TOO_LARGE_PROBLEM
    assert row.norm == pytest.approx(dense_norm(*random_factors(paths[0], 2, 0), 2.0), rel=1e-6)
    assert row.effective_rank_90 is None and row.effective_rank_95 is None
    assert analysis.weights is not None
    assert analysis.weights.unreadable.total == 2
    assert analysis.weights.dit_modules == 2  # the norms count in the totals


def test_factors_the_energy_math_refuses_become_a_problem_without_a_norm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.blockmap.errors import InvalidFactors
    from anima_merger.core.lora_analysis_weights import TOO_LARGE_PROBLEM

    path = write_factors(
        tmp_path / NAME, {BLOCK_MODULE: (*random_factors(BLOCK_MODULE, 2, 1), 2.0)}
    )

    def refusing(*args: object, **kwargs: object) -> float:
        raise InvalidFactors("no")

    monkeypatch.setattr("anima_merger.core.lora_analysis_weights.delta_energy", refusing)
    row = measured(run(path), BLOCK_MODULE)
    assert row.problem == TOO_LARGE_PROBLEM and row.norm is None and row.energy is None
