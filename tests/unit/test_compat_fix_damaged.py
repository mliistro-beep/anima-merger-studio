"""Damaged files in the conflict fix: NaN and infinity in a module are a result (the module is
copied and the user is told), everything else that cannot be read stops the job; a copy never turns
a finite number into infinity."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
import torch

from anima_merger.core.compat_fix import check_compat_fix
from anima_merger.core.compat_fix_errors import FixResultDamaged
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import (
    TensorNotFinite,
    TensorReadError,
    TensorValueTooLarge,
    open_tensors,
)
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import Code, Reliability
from tests.unit.compat_fix_helpers import (
    finding_text,
    first_blocks,
    fix_request,
    run_fix,
    two_loras,
)
from tests.unit.conversion_helpers import names_in_dir, poke_f32, stored

SMALL = first_blocks(3)
DOWN = "lora_unet_blocks_2_mlp_layer1.lora_down.weight"
UP = "lora_unet_blocks_2_mlp_layer1.lora_up.weight"
LOAD = "anima_merger.core.compat_fix_load"


def files(tmp_path: Path) -> tuple[Path, Path]:
    return two_loras(tmp_path, only=SMALL)


def leftovers(folder: Path) -> list[str]:
    return [n for n in names_in_dir(folder) if n not in ("ref.safetensors", "fix.safetensors")]


# a copy never turns a finite number into infinity -------------------------------------------


def test_a_finite_value_that_does_not_fit_the_precision_in_a_copied_module_is_refused(
    tmp_path: Path,
) -> None:
    ref, fix = files(tmp_path)
    poke_f32(fix, DOWN, 0, float("nan"))
    poke_f32(fix, UP, 3, 1e30)  # finite in float32, infinite in float16
    with pytest.raises(FixResultDamaged) as caught:
        run_fix(tmp_path, ref, fix, precision=Precision.FP16)
    text = str(caught.value)
    assert "blocks.2.mlp.layer1" in text and "do not fit fp16" in text
    assert "damaged values" in text and "Nothing was written" in text
    assert "bf16 holds much larger numbers" in text
    assert leftovers(tmp_path) == []
    with pytest.raises(FixResultDamaged):
        check_compat_fix(fix_request(ref, fix, precision=Precision.FP16))


def test_the_same_module_is_copied_in_a_precision_that_holds_it(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    poke_f32(fix, DOWN, 0, float("nan"))
    poke_f32(fix, UP, 3, 1e30)
    result, out = run_fix(tmp_path, ref, fix, precision=Precision.BF16)
    assert result.report.counts.left_out_problem == 1
    written = torch.frombuffer(bytearray(stored(out)[UP][2]), dtype=torch.bfloat16)
    assert bool(torch.isfinite(written[3])) and float(written[3]) == pytest.approx(1e30, rel=1e-2)


def test_values_that_are_already_not_finite_are_copied_and_listed(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    poke_f32(fix, DOWN, 0, float("nan"))
    poke_f32(fix, UP, 1, float("inf"))
    result, out = run_fix(tmp_path, ref, fix, precision=Precision.FP16)
    assert result.report.counts.left_out_problem == 1 and out.exists()
    values = torch.frombuffer(bytearray(stored(out)[DOWN][2]), dtype=torch.float16)
    assert bool(torch.isnan(values[0]))
    assert bool(
        torch.isinf(torch.frombuffer(bytearray(stored(out)[UP][2]), dtype=torch.float16)[1])
    )


# the finding of a module with NaN says what is in the file ------------------------------------


def test_a_module_with_nan_in_the_lora_to_fix_says_the_file_contains_it_and_what_to_do(
    tmp_path: Path,
) -> None:
    ref, fix = files(tmp_path)
    poke_f32(fix, DOWN, 0, float("nan"))
    report = run_fix(tmp_path, ref, fix)[0].report
    text = finding_text(report, Code.FIX_MODULE_PROBLEM)
    assert "blocks.2.mlp.layer1" in text
    assert "The written file contains NaN or infinite numbers in 1 module" in text
    assert "come from the source LoRA, which holds them, not from the fix" in text
    assert "Check the source LoRA with the analyze command" in text
    assert "retrain it or use another epoch" in text
    found = next(f for f in report.findings if f.code is Code.FIX_MODULE_PROBLEM)
    assert found.reliability is Reliability.CERTAIN


def test_a_nan_in_the_reference_does_not_say_the_file_contains_nan(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    poke_f32(ref, DOWN, 0, float("nan"))
    text = finding_text(run_fix(tmp_path, ref, fix)[0].report, Code.FIX_MODULE_PROBLEM)
    assert "contains NaN" not in text and "download or save it again" in text


def test_factors_too_large_to_measure_in_the_lora_to_fix_do_not_say_nan(tmp_path: Path) -> None:
    from tests.unit.compat_helpers import factors_lora, random_fn

    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)

    def huge(module):  # type: ignore[no-untyped-def]
        down, up = random_fn(2)(module)
        return down * 1e38, up * 1e38

    fix = factors_lora(tmp_path, "fix.safetensors", huge, only=SMALL)
    text = finding_text(run_fix(tmp_path, ref, fix)[0].report, Code.FIX_MODULE_PROBLEM)
    assert "contains NaN" not in text


# only "not finite" is a problem of the module; any other read error stops the job -------------


def test_not_finite_is_its_own_kind_of_read_error(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    poke_f32(fix, DOWN, 0, float("nan"))
    assert issubclass(TensorNotFinite, TensorReadError)
    with open_tensors(read_header(fix)) as reader, pytest.raises(TensorNotFinite):
        reader.read(DOWN)
    with open_tensors(read_header(fix)) as reader, pytest.raises(TensorNotFinite):
        reader.read_raw(DOWN)
    with open_tensors(read_header(fix)) as reader:
        assert reader.read(UP).shape[0] > 0


def failing_read(name: str, error: Callable[[Path], TensorReadError]) -> Callable[..., object]:
    """`read_factors` that fails with `error` for the file called `name` and works for the other."""
    from anima_merger.core.lora_delta import read_factors

    def read(reader: object, source: LoraSource, module: object) -> object:
        path = source.parsed.path
        if path.name == name:
            raise error(path)
        return read_factors(reader, source, module)  # type: ignore[arg-type]

    return read


ERRORS: dict[str, Callable[[Path], TensorReadError]] = {
    "memory": lambda p: TensorReadError(
        p, "there is not enough memory to read tensor x (100 bytes). Close other programs"
    ),
    "dtype": lambda p: TensorReadError(
        p, "tensor x has dtype I64, which is not a weight dtype this app reads"
    ),
    "too large": lambda p: TensorValueTooLarge(p, "tensor x holds a value too large for this app"),
    "missing": lambda p: TensorReadError(p, "there is no tensor x"),
}


@pytest.mark.parametrize("which", ["ref.safetensors", "fix.safetensors"])
@pytest.mark.parametrize("kind", list(ERRORS))
def test_a_read_error_that_is_not_about_non_finite_values_stops_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str, kind: str
) -> None:
    ref, fix = files(tmp_path)
    monkeypatch.setattr(f"{LOAD}.read_factors", failing_read(which, ERRORS[kind]))
    with pytest.raises(TensorReadError) as caught:
        run_fix(tmp_path, ref, fix)
    assert type(caught.value) is not TensorNotFinite
    assert leftovers(tmp_path) == []
    with pytest.raises(TensorReadError):
        check_compat_fix(fix_request(ref, fix))


def test_a_tensor_over_the_size_limit_stops_the_job_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, fix = files(tmp_path)
    small = partial(open_tensors, max_tensor_bytes=1)
    monkeypatch.setattr("anima_merger.core.compat_fix_tensors.open_tensors", small)
    with pytest.raises(TensorReadError, match="more than the limit"):
        run_fix(tmp_path, ref, fix)
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("which", ["ref.safetensors", "fix.safetensors"])
def test_non_finite_values_in_either_lora_are_still_a_problem_of_the_module(
    tmp_path: Path, which: str
) -> None:
    ref, fix = files(tmp_path)
    poke_f32(ref if which == "ref.safetensors" else fix, UP, 0, float("-inf"))
    report = run_fix(tmp_path, ref, fix)[0].report
    (problem,) = report.problems
    assert problem.name == which and report.counts.left_out_problem == 1
