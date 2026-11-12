"""Running the check: cancel, progress, damaged files, changed files, odd inputs."""

import os
import warnings
from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_types import CompatReport, Light
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_merge_errors import LoraNotMergeable, LoraSizesDiffer
from anima_merger.core.safety_types import Code
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_errors import BlockCountMismatch
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_helpers import (
    FactorFn,
    dense_for,
    factors_lora,
    only_pair,
    oracle,
    random_fn,
    run,
    run_paths,
)
from tests.unit.conversion_helpers import poke_f32
from tests.unit.lora_merge_helpers import entry

DOWN_NAN = "lora_unet_blocks_2_mlp_layer1.lora_down.weight"


def factor_bytes(path: Path) -> int:
    return sum(
        info.nbytes
        for key, info in read_header(path).tensors.items()
        if key.endswith((".lora_down.weight", ".lora_up.weight"))
    )


def test_cancel_is_asked_before_each_module_and_stops_the_run(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    asked: list[int] = []

    def cancel() -> bool:
        asked.append(1)
        return len(asked) == 4

    with pytest.raises(Cancelled):
        run([entry(a), entry(b)], cancel=cancel)
    assert len(asked) == 4


def test_progress_counts_the_bytes_of_the_factors_to_the_total(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2, rank=3))
    calls: list[tuple[int, int]] = []
    run([entry(a), entry(b)], progress=lambda done, total: calls.append((done, total)))
    expected = factor_bytes(a) + factor_bytes(b)
    assert len(calls) == 280
    assert {total for _, total in calls} == {expected}
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)
    assert calls[-1] == (expected, expected)


def test_progress_includes_the_base_tensors(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    calls: list[tuple[int, int]] = []
    run(
        [entry(a), entry(b)],
        base=read_header(ckpt),
        progress=lambda done, total: calls.append((done, total)),
    )
    tensors = read_header(ckpt).tensors
    base_bytes = sum(tensors[f"net.{module}.weight"].nbytes for module in dense_for(a, 1.0))
    assert calls[-1][0] == calls[-1][1] == factor_bytes(a) + factor_bytes(b) + base_bytes


def test_a_tensor_with_nan_is_a_problem_and_the_module_is_left_out_for_that_lora(
    tmp_path: Path,
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    header = read_header(a)
    poke_f32(a, DOWN_NAN, 0, float("nan"))
    assert DOWN_NAN in header.tensors
    report = run_paths(a, b)
    (problem,) = report.problems
    assert (problem.lora, problem.name, problem.module) == (
        0,
        "a.safetensors",
        "blocks.2.mlp.layer1",
    )
    assert "NaN" in problem.problem or "infinite" in problem.problem
    (finding,) = [f for f in report.findings if f.code is Code.COMPAT_MODULE_PROBLEM]
    assert "blocks.2.mlp.layer1" in finding.message
    pair = only_pair(report)
    assert pair.modules_only_b == 1
    dense = dense_for(a, 1.0)
    del dense["blocks.2.mlp.layer1"]
    want = oracle(dense, dense_for(b, 1.0))
    assert pair.total.cosine == pytest.approx(want.cosine, abs=1e-6)
    assert pair.total.strength_ratio == pytest.approx(want.ratio, abs=1e-6)


def scaled_to(biggest: float) -> FactorFn:
    def make(module):  # type: ignore[no-untyped-def]
        down, up = random_fn(1)(module)
        return down / down.abs().max() * biggest, up / up.abs().max() * biggest

    return make


def outcome(entries) -> object:  # type: ignore[no-untyped-def]
    """The report of a run, or the exception it raised; any warning counts as an exception."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            return run(entries)
        except Exception as error:  # noqa: BLE001 - the test looks at what was raised
            return error


def test_large_factors_that_fit_are_measured_without_overflow(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", scaled_to(1e30))
    b = factors_lora(tmp_path, "b.safetensors", scaled_to(1e30))
    result = outcome([entry(a), entry(b)])
    assert isinstance(result, CompatReport)
    assert result.problems == ()
    pair = only_pair(result)
    assert pair.total.cosine == pytest.approx(1.0, abs=1e-6)
    assert pair.total.strength_ratio == pytest.approx(2.0, abs=1e-6)


def test_factors_at_the_float32_limit_become_problems_not_exceptions(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", scaled_to(3.0e38))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    result = outcome([entry(a), entry(b)])
    assert isinstance(result, CompatReport)
    assert {p.lora for p in result.problems} == {0}
    assert len(result.problems) == 280
    assert result.loras[0].dit_modules == 0


@pytest.mark.parametrize("exponent", [*range(110, 121), 308])
def test_a_huge_strength_on_large_factors_is_always_a_result(tmp_path: Path, exponent: int) -> None:
    fn = scaled_to(1e19)  # the repro of the review: values of 1e19 at a strength of 1e115
    a = factors_lora(tmp_path, "a.safetensors", fn)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    result = outcome([entry(a, 10.0**exponent), entry(b)])
    assert isinstance(result, CompatReport), repr(result)
    assert result.light in (Light.GREEN, Light.YELLOW, Light.RED)


def test_a_strength_too_large_to_measure_makes_problems_not_an_exception(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    report = run([entry(a), entry(b, 1e200)])
    assert len(report.problems) == 280
    assert {p.lora for p in report.problems} == {1}
    assert "too large" in report.problems[0].problem
    pair = only_pair(report)
    assert pair.total.cosine is None
    assert pair.light is Light.GREEN


def test_a_lora_with_alpha_zero_has_no_update_and_is_not_an_error(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    zero = factors_lora(tmp_path, "zero.safetensors", random_fn(2), alpha=0.0)
    report = run_paths(a, zero)
    assert report.loras[1].dit_modules == 0
    pair = only_pair(report)
    assert pair.total.cosine is None
    assert pair.total.strength_ratio == pytest.approx(1.0)
    assert pair.modules_only_a == 280


def test_the_peft_and_kohya_formats_of_the_same_factors_are_the_same_update(
    tmp_path: Path,
) -> None:
    kohya = factors_lora(tmp_path, "k.safetensors", random_fn(1))
    peft = factors_lora(tmp_path, "p.safetensors", random_fn(1), fmt="peft")
    assert only_pair(run_paths(kohya, peft)).total.cosine == pytest.approx(1.0, abs=1e-6)


def test_a_source_that_changes_while_the_check_runs_is_refused(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    state = {"calls": 0}

    def cancel() -> bool:
        state["calls"] += 1
        if state["calls"] == 5:
            os.utime(a, ns=(1_000_000_000, 1_000_000_000))
        return False

    with pytest.raises(FileChanged):
        run([entry(a), entry(b)], cancel=cancel)


def test_a_checkpoint_given_as_a_lora_is_refused_with_the_merge_error(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    with pytest.raises(LoraNotMergeable):
        run([entry(ckpt), entry(b)])


def test_block_weights_for_another_generation_than_the_target_are_refused(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    wrong = BlockWeights(build_profile(GENERATIONS[40]))
    with pytest.raises(BlockCountMismatch):
        run([entry(a), entry(b, 1.0, wrong)])


def test_results_are_plain_values_that_compare_equal_between_runs(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    first, second = run_paths(a, b), run_paths(a, b)
    assert first == second
    assert torch.isfinite(torch.tensor(first.combined.strength_ratio or 0.0))


def test_a_module_with_an_all_zero_matrix_has_no_update(tmp_path: Path) -> None:
    def zero_in_block_zero(module):  # type: ignore[no-untyped-def]
        down, up = random_fn(2)(module)
        return (down, torch.zeros_like(up)) if module.path.startswith("blocks.0.") else (down, up)

    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", zero_in_block_zero)
    report = run_paths(a, b)
    assert report.problems == ()
    assert report.loras[1].dit_modules == 270
    pair = only_pair(report)
    assert pair.blocks[0].share_b == 0.0
    assert pair.modules_only_a == 10


def test_text_encoder_modules_have_no_base_tensor(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), text_encoder=True)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2), text_encoder=True)
    report = run([entry(a), entry(b)], base=read_header(ckpt))
    assert report.problems == ()
    assert report.combined.relative_to_touched_base is not None
    assert only_pair(report).text_encoder is not None


def test_loras_made_for_different_model_sizes_are_refused_with_what_to_do(tmp_path: Path) -> None:
    from dataclasses import replace

    from tests.synthetic import TINY_DIMS, write_lora

    narrow = write_lora(tmp_path / "narrow.safetensors", blocks=28, values="random", seed=1)
    wide = write_lora(
        tmp_path / "wide.safetensors",
        blocks=28,
        values="random",
        seed=2,
        dims=replace(TINY_DIMS, hidden=16),
    )
    with pytest.raises(Exception) as caught:  # noqa: PT011 - the type is asserted below
        run([entry(narrow), entry(wide)])
    assert isinstance(caught.value, LoraSizesDiffer), repr(caught.value)
    text = str(caught.value)
    assert "narrow.safetensors" in text and "wide.safetensors" in text
    assert "blocks.0." in text
    assert "different model sizes cannot be compared" in text
