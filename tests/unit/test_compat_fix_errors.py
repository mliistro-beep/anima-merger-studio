"""The refusals of the conflict fix that come from the numbers: a rank above the limit, a result
with damaged values, a failure of the computer, and the same content twice."""

import shutil
import struct
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
import torch

from anima_merger.core.compat_fix import check_compat_fix
from anima_merger.core.compat_fix_errors import (
    FixMathFailed,
    FixOutOfMemory,
    FixRankTooLarge,
    FixResultDamaged,
    FixSameFile,
)
from anima_merger.core.compat_fix_plan import REFERENCE
from anima_merger.core.compat_fix_thresholds import MAX_FIX_RANK
from anima_merger.core.compat_measures import Factors, measure_module
from anima_merger.core.compat_module import ModuleInfo
from anima_merger.core.precision import Precision
from tests.st_files import write_safetensors
from tests.synthetic import lora_layout
from tests.unit.compat_fix_helpers import (
    first_blocks,
    fix_request,
    in_blocks,
    run_fix,
    two_loras,
)
from tests.unit.compat_helpers import factors_lora, random_fn
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.epochs_helpers import scaled

SMALL = first_blocks(2)
OUTSIDE = "anima_merger.core.compat_fix_correct"


def no_reading(*_: object, **__: object) -> None:
    raise AssertionError("a tensor was read")


def files(tmp_path: Path) -> tuple[Path, Path]:
    return two_loras(tmp_path, only=SMALL)


def leftovers(folder: Path) -> list[str]:
    return [n for n in names_in_dir(folder) if n not in ("ref.safetensors", "fix.safetensors")]


def high_rank_lora(folder: Path, name: str, rank: int, *, low_blocks: tuple[int, ...] = ()) -> Path:
    """Header-only trouble: zero-filled factors of this rank in the modules of block 0, and of
    rank 2 in the modules of the blocks `low_blocks`."""
    chosen: dict[str, tuple[str, tuple[int, ...]]] = {}
    for block, block_rank in ((0, rank), *((b, 2) for b in low_blocks)):
        layout = lora_layout(28, modules="standard", rank=block_rank)
        chosen |= {k: ("F32", s) for k, s in layout.items() if f"_blocks_{block}_" in k}
    alphas = {k: struct.pack("<f", 1.0) for k in chosen if k.endswith(".alpha")}
    return write_safetensors(folder / name, chosen, data=alphas)


# the rank ------------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["reference", "fixed"])
def test_a_rank_above_the_limit_is_refused_before_any_tensor_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    ok = factors_lora(tmp_path, "ok.safetensors", random_fn(1), only=first_blocks(1))
    big = high_rank_lora(tmp_path, "big.safetensors", MAX_FIX_RANK + 1)

    monkeypatch.setattr("anima_merger.core.compat_fix_tensors.open_tensors", no_reading)
    ref, fix = (big, ok) if which == "reference" else (ok, big)
    for call in (check_compat_fix, lambda r: run_fix(tmp_path, ref, fix)):
        with pytest.raises(FixRankTooLarge) as caught:
            call(fix_request(ref, fix))
        text = str(caught.value)
        assert f"rank {MAX_FIX_RANK + 1}" in text and str(MAX_FIX_RANK) in text
        assert "big.safetensors" in text and "lora-resize" in text
    assert "out.safetensors" not in names_in_dir(tmp_path)


def test_the_largest_rank_is_accepted(tmp_path: Path) -> None:
    ok = factors_lora(tmp_path, "ok.safetensors", random_fn(1), only=first_blocks(1))
    big = high_rank_lora(tmp_path, "big.safetensors", MAX_FIX_RANK)
    # not run (it would take long): the plan accepts it, and amount 0 reads nothing heavy
    request = fix_request(ok, big, amount=0.0, hash_sources=False)
    assert check_compat_fix(request).report.counts.corrected == 0


@pytest.mark.parametrize("which", ["reference", "fixed"])
def test_a_high_rank_is_refused_even_when_the_amount_is_0_because_the_pair_is_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    ok = factors_lora(tmp_path, "ok.safetensors", random_fn(1), only=first_blocks(1))
    big = high_rank_lora(tmp_path, "big.safetensors", 1100)
    monkeypatch.setattr("anima_merger.core.compat_fix_tensors.open_tensors", no_reading)
    ref, fix = (big, ok) if which == "reference" else (ok, big)
    with pytest.raises(FixRankTooLarge, match="rank 1100"):
        check_compat_fix(fix_request(ref, fix, amount=0.0))
    assert "out.safetensors" not in names_in_dir(tmp_path)


@pytest.mark.parametrize("which", ["reference", "fixed"])
def test_a_high_rank_module_outside_the_chosen_blocks_is_refused_because_it_is_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    ok = factors_lora(tmp_path, "ok.safetensors", random_fn(1), only=first_blocks(2))
    big = high_rank_lora(tmp_path, "big.safetensors", 1100, low_blocks=(1,))
    monkeypatch.setattr("anima_merger.core.compat_fix_tensors.open_tensors", no_reading)
    ref, fix = (big, ok) if which == "reference" else (ok, big)
    with pytest.raises(FixRankTooLarge, match="blocks.0."):  # block 0 is outside blocks={1}
        run_fix(tmp_path, ref, fix, blocks={1})
    assert "out.safetensors" not in names_in_dir(tmp_path)


def test_a_high_rank_module_that_only_one_lora_has_is_not_refused(tmp_path: Path) -> None:
    # A module only the LoRA to fix has is copied, and one only the reference has is read for its
    # share of the strength: one LoRA is no pair, so there is no QR and no SVD of it and the limit
    # does not apply. The factors are zeros here, so reading them is cheap.
    ok = factors_lora(tmp_path, "ok.safetensors", random_fn(1), only=in_blocks(1))
    big = high_rank_lora(tmp_path, "big.safetensors", 1100, low_blocks=(1,))
    as_fixed = check_compat_fix(fix_request(ok, big, hash_sources=False)).report.counts
    assert as_fixed.copied_only_fixed == 10  # the 10 modules of block 0
    as_reference = check_compat_fix(fix_request(big, ok, hash_sources=False)).report.counts
    assert as_reference.copied_no_update == 10  # block 1: the zeros of big are no update


# a result with damaged values -----------------------------------------------------------------


def test_a_result_with_nan_is_refused_and_nothing_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, fix = files(tmp_path)

    def nan_up(up: torch.Tensor, *_: object) -> torch.Tensor:
        return torch.full_like(up, float("nan"))

    monkeypatch.setattr(f"{OUTSIDE}.project_up", nan_up)
    with pytest.raises(FixResultDamaged) as caught:
        run_fix(tmp_path, ref, fix)
    text = str(caught.value)
    assert "blocks.0." in text and "NaN or infinite" in text and "damaged values" in text
    assert "Nothing was written" in text and "analyze command" in text
    assert leftovers(tmp_path) == []


def test_a_result_that_does_not_fit_the_precision_is_refused(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", scaled(random_fn(2), 1e10), only=SMALL)
    with pytest.raises(FixResultDamaged) as caught:
        run_fix(tmp_path, ref, fix, precision=Precision.FP16)
    text = str(caught.value)
    assert "do not fit fp16" in text and "damaged values" in text and "Nothing was written" in text
    assert leftovers(tmp_path) == []
    with pytest.raises(FixResultDamaged):
        check_compat_fix(fix_request(ref, fix, precision=Precision.FP16))


def test_a_wider_precision_holds_the_same_values(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", scaled(random_fn(2), 1e10), only=SMALL)
    assert run_fix(tmp_path, ref, fix, precision=Precision.BF16)[0].report.changed


# failures of the computer ---------------------------------------------------------------------


def failing(error: BaseException) -> Callable[..., torch.Tensor]:
    def fail(*_: object, **__: object) -> torch.Tensor:
        raise error

    return fail


@pytest.mark.parametrize("function", ["reference_output_directions", "reference_directions"])
def test_a_linear_algebra_failure_says_what_module_and_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, function: str
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr(f"{OUTSIDE}.{function}", failing(LIN_ALG_ERROR("no converge")))
    side = "input" if function == "reference_directions" else "output"
    with pytest.raises(FixMathFailed) as caught:
        run_fix(tmp_path, ref, fix, side=side)
    text = str(caught.value)
    assert "blocks.0." in text and "could not compute" in text and "no converge" in text
    assert "other LoRA as the reference" in text or "analyze" in text
    assert leftovers(tmp_path) == []


LIN_ALG_ERROR = vars(torch.linalg)["LinAlgError"]  # not in the type stubs of torch
MEMORY_FAILURES = [
    torch.OutOfMemoryError("CUDA out of memory"),
    MemoryError(),
    RuntimeError("[enforce fail] DefaultCPUAllocator: not enough memory"),
    RuntimeError("[enforce fail at alloc_cpu.cpp] DefaultCPUAllocator: can't allocate memory"),
    RuntimeError("The process is Out Of Memory"),
]
UNRELATED = [
    "odd",
    "invalid memory layout of the tensor",
    "expected a memory format of channels_last",
    "shape mismatch",
]


@pytest.mark.parametrize("error", MEMORY_FAILURES)
def test_running_out_of_memory_says_to_free_memory_and_fix_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr(f"{OUTSIDE}.reference_output_directions", failing(error))
    with pytest.raises(FixOutOfMemory) as caught:
        run_fix(tmp_path, ref, fix)
    assert "ran out of memory" in str(caught.value) and "Close other programs" in str(caught.value)
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("text", UNRELATED)
def test_an_unrelated_runtime_error_is_not_blamed_on_the_lora_or_the_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr(f"{OUTSIDE}.project_up", failing(RuntimeError(text)))
    with pytest.raises(RuntimeError) as caught:
        run_fix(tmp_path, ref, fix)
    assert type(caught.value) is RuntimeError and str(caught.value) == text
    assert leftovers(tmp_path) == []


# failures in the measure and in the encoding are typed like those of the correction -----------

MEASURE = "anima_merger.core.compat_fix_measure"


@pytest.mark.parametrize("error", [LIN_ALG_ERROR("no converge"), *MEMORY_FAILURES])
def test_a_failure_while_measuring_before_and_after_is_typed_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr(f"{MEASURE}.measure_module", failing(error))
    expected = FixMathFailed if isinstance(error, LIN_ALG_ERROR) else FixOutOfMemory
    with pytest.raises(expected) as caught:
        run_fix(tmp_path, ref, fix)
    assert "blocks.0." in str(caught.value) and "fix.safetensors" in str(caught.value)
    assert leftovers(tmp_path) == []
    with pytest.raises(expected):
        check_compat_fix(fix_request(ref, fix))


def test_an_unrelated_runtime_error_while_measuring_propagates_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr(f"{MEASURE}.measure_module", failing(RuntimeError("odd")))
    with pytest.raises(RuntimeError, match="^odd$"):
        run_fix(tmp_path, ref, fix)
    assert leftovers(tmp_path) == []


def test_a_failure_while_measuring_a_module_only_the_reference_has_is_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=first_blocks(3))
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=first_blocks(2))
    real = measure_module

    def only_the_reference(info: ModuleInfo, parts: Mapping[int, Factors], base: float | None):  # type: ignore[no-untyped-def]
        if set(parts) == {REFERENCE}:
            raise LIN_ALG_ERROR("no converge")
        return real(info, parts, base)

    monkeypatch.setattr(f"{MEASURE}.measure_module", only_the_reference)
    with pytest.raises(FixMathFailed, match="blocks.2.") as caught:
        run_fix(tmp_path, ref, fix)
    assert "ref.safetensors" in str(caught.value) or "fix.safetensors" in str(caught.value)
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("error", MEMORY_FAILURES)
def test_running_out_of_memory_while_encoding_is_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr("anima_merger.core.compat_fix_tensors.encode_tensor", failing(error))
    with pytest.raises(FixOutOfMemory, match="blocks.0."):
        run_fix(tmp_path, ref, fix)
    assert leftovers(tmp_path) == []


def test_a_damaged_result_is_not_taken_for_a_failure_of_the_computer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr(f"{OUTSIDE}.project_up", lambda up, *_: torch.full_like(up, float("inf")))
    with pytest.raises(FixResultDamaged):
        run_fix(tmp_path, ref, fix)


# the same content twice -----------------------------------------------------------------------


def test_a_copy_of_the_reference_is_not_a_pair_and_nothing_is_written(tmp_path: Path) -> None:
    ref, _ = files(tmp_path)
    copy = tmp_path / "copy.safetensors"
    shutil.copyfile(ref, copy)
    with pytest.raises(FixSameFile, match="same content") as caught:
        run_fix(tmp_path, ref, copy)
    assert "Choose two different LoRAs" in str(caught.value)
    assert names_in_dir(tmp_path) == ["copy.safetensors", "fix.safetensors", "ref.safetensors"]
