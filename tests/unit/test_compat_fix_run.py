"""Running the conflict fix: the check, the file, the refusals, cancel, progress, problems, the
precision, the recipe and the metadata."""

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.compat_fix import check_compat_fix
from anima_merger.core.compat_fix_errors import (
    FixBlocksOutOfRange,
    FixGenerationsDiffer,
    FixResultDamaged,
    NothingToCorrect,
)
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_merge_errors import (
    LoraNotMergeable,
    LoraSizesDiffer,
    UnsupportedStoredType,
)
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.precision import Precision
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.recipe_lora_fix import read_lora_fix_recipe
from anima_merger.core.safety_types import Code
from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, lora_layout, write_lora
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_fix_helpers import (
    codes,
    finding_text,
    first_blocks,
    fix_request,
    in_blocks,
    run_fix,
    tensors_of,
    two_loras,
)
from tests.unit.compat_helpers import factors_lora, only_pair, random_fn, run_paths
from tests.unit.conversion_helpers import names_in_dir, poke_f32, stored
from tests.unit.epochs_helpers import scaled
from tests.unit.lora_merge_helpers import make_lora

SMALL = first_blocks(3)
DOWN_NAN = "lora_unet_blocks_2_mlp_layer1.lora_down.weight"


def files(tmp_path: Path, **options: object) -> tuple[Path, Path]:
    return two_loras(tmp_path, only=SMALL, **options)  # type: ignore[arg-type]


def leftovers(folder: Path) -> list[str]:
    return [n for n in names_in_dir(folder) if n not in ("ref.safetensors", "fix.safetensors")]


# the check and the file ----------------------------------------------------------------------


def test_the_check_computes_the_report_and_writes_nothing(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    dest = tmp_path / "out.safetensors"
    check = check_compat_fix(fix_request(ref, fix), dest)
    assert not dest.exists() and leftovers(tmp_path) == []
    result, out = run_fix(tmp_path, ref, fix)
    assert check.report == result.report
    assert check.recipe == result.recipe.with_hashes([None, None])
    assert check.estimated_bytes == out.stat().st_size == result.size_bytes
    assert result.path == out


def test_the_check_without_a_destination_works_too(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    check = check_compat_fix(fix_request(ref, fix, hash_sources=False))
    _, out = run_fix(tmp_path, ref, fix, hash_sources=False)
    assert check.estimated_bytes == out.stat().st_size


def test_the_file_is_a_new_lora_with_the_keys_of_the_fixed_one_and_no_partial(
    tmp_path: Path,
) -> None:
    ref, fix = files(tmp_path, alpha=1.0)
    result, out = run_fix(tmp_path, ref, fix)
    assert read_header(out).tensors.keys() == read_header(fix).tensors.keys()
    assert leftovers(tmp_path) == ["out.safetensors"]
    assert result.report.counts.total == len(read_header(fix).tensors) // 3


def test_the_format_of_the_output_is_the_one_of_the_fixed_lora(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL, fmt="peft")
    _, out = run_fix(tmp_path, ref, fix)
    assert set(tensors_of(out)) == set(tensors_of(fix))
    assert all(k.startswith("diffusion_model.") for k in tensors_of(out))


def test_two_loras_of_a_larger_generation_are_fixed_too(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=in_blocks(0, 1, 30), blocks=40)
    result, _ = run_fix(tmp_path, ref, fix)
    assert result.report.target_blocks == 40 and len(result.report.by_block) == 40


# refusals ------------------------------------------------------------------------------------


def test_loras_of_different_generations_are_refused_with_what_to_do(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)
    fix = factors_lora(
        tmp_path, "fix.safetensors", random_fn(2), only=in_blocks(0, 1, 30), blocks=40
    )
    for call in (check_compat_fix, None):
        with pytest.raises(FixGenerationsDiffer, match="does not remap") as caught:
            if call is None:
                run_fix(tmp_path, ref, fix)
            else:
                call(fix_request(ref, fix))
        assert "made for 40 blocks" in str(caught.value) and "for 28" in str(caught.value)
        assert "Remap the smaller one to the generation of the other first" in str(caught.value)
    assert leftovers(tmp_path) == []


def test_the_generation_given_by_the_user_counts(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    with pytest.raises(FixGenerationsDiffer):
        check_compat_fix(fix_request(ref, fix, fix_source_blocks=40))


def test_modules_of_other_sizes_are_refused(tmp_path: Path) -> None:
    narrow = write_lora(tmp_path / "ref.safetensors", blocks=28, values="random", seed=1)
    wide = write_lora(
        tmp_path / "fix.safetensors",
        blocks=28,
        values="random",
        seed=2,
        dims=replace(TINY_DIMS, hidden=16),
    )
    with pytest.raises(LoraSizesDiffer, match="different sizes") as caught:
        check_compat_fix(fix_request(narrow, wide))
    assert "Fix a LoRA only against one made for the same Anima model" in str(caught.value)


def test_a_file_that_is_not_a_plain_lora_is_refused(tmp_path: Path) -> None:
    ref, _ = files(tmp_path)
    checkpoint = make_checkpoint(tmp_path)
    with pytest.raises(LoraNotMergeable):
        check_compat_fix(fix_request(ref, checkpoint))
    stem = "lora_unet_blocks_0_self_attn_q_proj"
    loha = write_safetensors(
        tmp_path / "loha.safetensors",
        {f"{stem}.hada_w1_a": ("F32", (2, 8)), f"{stem}.hada_w1_b": ("F32", (8, 2))},
    )
    with pytest.raises(LoraNotMergeable):
        check_compat_fix(fix_request(loha, ref))


def test_no_module_in_common_is_nothing_to_correct(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=first_blocks(1))
    fix = factors_lora(
        tmp_path, "fix.safetensors", random_fn(2), only=lambda m: m.path.startswith("blocks.1.")
    )
    with pytest.raises(NothingToCorrect, match="no module in common") as caught:
        run_fix(tmp_path, ref, fix)
    assert "Use them together as they are" in str(caught.value)
    assert leftovers(tmp_path) == []


def test_blocks_without_a_shared_module_are_nothing_to_correct(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    with pytest.raises(
        NothingToCorrect, match="none of the modules the two LoRAs have in common"
    ) as caught:
        check_compat_fix(fix_request(ref, fix, blocks={10, 11}))
    assert "blocks 10, 11" in str(caught.value) and "leave the blocks out" in str(caught.value)


def test_a_block_outside_the_generation_is_refused(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    with pytest.raises(FixBlocksOutOfRange, match="numbered 0 to 27") as caught:
        run_fix(tmp_path, ref, fix, blocks={1, 28, 99})
    assert "blocks 28, 99 do not exist" in str(caught.value)
    with pytest.raises(FixBlocksOutOfRange, match="block 40 does not exist"):
        check_compat_fix(fix_request(ref, fix, blocks={40}))
    assert leftovers(tmp_path) == []


def test_a_destination_that_exists_is_never_overwritten(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    dest = tmp_path / "out.safetensors"
    dest.write_bytes(b"precious")
    with pytest.raises(SafeWriteError):
        run_fix(tmp_path, ref, fix)
    with pytest.raises(SafeWriteError):
        check_compat_fix(fix_request(ref, fix), dest)
    assert dest.read_bytes() == b"precious"


def test_a_source_or_a_protected_file_is_never_the_destination(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    before = fix.read_bytes()
    for name in ("fix.safetensors", "ref.safetensors"):
        with pytest.raises(SafeWriteError, match="input"):
            run_fix(tmp_path, ref, fix, name=name)
    other = tmp_path / "other.safetensors"
    with pytest.raises(SafeWriteError):
        run_fix(tmp_path, ref, fix, name="other.safetensors", protected=[other])
    assert fix.read_bytes() == before and leftovers(tmp_path) == []


def test_a_lora_stored_in_float64_needs_a_precision(tmp_path: Path) -> None:
    ref, _ = files(tmp_path)
    layout = lora_layout(28, modules="standard")
    wide = write_safetensors(
        tmp_path / "wide.safetensors", {k: ("F64", s) for k, s in layout.items()}
    )
    with pytest.raises(UnsupportedStoredType, match="F64") as caught:
        check_compat_fix(fix_request(ref, wide))
    assert "Choose an output precision" in str(caught.value)


# cancel, progress, changed sources ----------------------------------------------------------


def test_cancel_before_the_first_module_leaves_nothing(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    with pytest.raises(Cancelled):
        run_fix(tmp_path, ref, fix, cancel=lambda: True)
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("after", [1, 7, 20])
def test_cancel_in_the_middle_removes_the_partial_file(tmp_path: Path, after: int) -> None:
    ref, fix = files(tmp_path)
    asked = []

    def cancel() -> bool:
        asked.append(1)
        return len(asked) > after

    with pytest.raises(Cancelled):
        run_fix(tmp_path, ref, fix, cancel=cancel)
    assert leftovers(tmp_path) == []


def test_the_check_can_be_cancelled_too(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    with pytest.raises(Cancelled):
        check_compat_fix(fix_request(ref, fix), cancel=lambda: True)


@pytest.mark.parametrize("hash_sources", [True, False])
def test_progress_counts_bytes_and_reaches_the_total(tmp_path: Path, hash_sources: bool) -> None:
    ref, fix = files(tmp_path)
    seen: list[tuple[int, int]] = []
    run_fix(
        tmp_path, ref, fix, progress=lambda d, t: seen.append((d, t)), hash_sources=hash_sources
    )
    assert seen and seen[-1][0] == seen[-1][1]
    assert len({t for _, t in seen}) == 1
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    hashed = read_header(ref).file_size + read_header(fix).file_size if hash_sources else 0
    assert seen[-1][1] > hashed


def test_the_check_reports_progress_to_its_total(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    seen: list[tuple[int, int]] = []
    check_compat_fix(fix_request(ref, fix), progress=lambda d, t: seen.append((d, t)))
    assert seen[-1][0] == seen[-1][1] > 0


def test_a_source_that_changes_while_running_is_never_published(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    calls = []

    def cancel() -> bool:
        calls.append(1)
        if len(calls) == 5:
            os.utime(fix, ns=(1_000_000_000, 1_000_000_000))
        return False

    with pytest.raises(FileChanged):
        run_fix(tmp_path, ref, fix, cancel=cancel)
    assert leftovers(tmp_path) == []


def test_an_error_in_the_middle_removes_the_partial_file(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", scaled(random_fn(2), 1e10), only=SMALL)
    with pytest.raises(FixResultDamaged, match="fp16"):
        run_fix(tmp_path, ref, fix, precision=Precision.FP16)
    assert leftovers(tmp_path) == []


# problems in the files are results ----------------------------------------------------------


def test_a_module_with_nan_in_the_fixed_lora_is_copied_and_listed(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    poke_f32(fix, DOWN_NAN, 0, float("nan"))
    result, out = run_fix(tmp_path, ref, fix)
    (problem,) = result.report.problems
    assert (problem.lora, problem.name, problem.module) == (
        1,
        "fix.safetensors",
        "blocks.2.mlp.layer1",
    )
    assert "NaN" in problem.problem or "infinite" in problem.problem
    assert result.report.counts.left_out_problem == 1 and result.report.counts.corrected == 29
    assert stored(out)[DOWN_NAN] == stored(fix)[DOWN_NAN]
    text = finding_text(result.report, Code.FIX_MODULE_PROBLEM)
    assert (
        "blocks.2.mlp.layer1" in text
        and "1 module " in text
        and "copied (converted if the precision is different)" in text
    )


def test_a_module_with_nan_in_the_reference_leaves_the_fixed_module_as_it_is(
    tmp_path: Path,
) -> None:
    ref, fix = files(tmp_path)
    poke_f32(ref, DOWN_NAN, 3, float("inf"))
    result, out = run_fix(tmp_path, ref, fix)
    (problem,) = result.report.problems
    assert (problem.lora, problem.name) == (0, "ref.safetensors")
    assert stored(out)[DOWN_NAN] == stored(fix)[DOWN_NAN]
    assert result.report.counts.left_out_problem == 1 and result.report.counts.corrected == 29


def test_factors_too_large_to_measure_are_a_problem_not_an_error(tmp_path: Path) -> None:
    def huge(module):  # type: ignore[no-untyped-def]
        down, up = random_fn(1)(module)
        return (down * 1e38, up * 1e38) if ".mlp." in module.path else (down, up)

    ref = factors_lora(tmp_path, "ref.safetensors", huge, only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL)
    result, out = run_fix(tmp_path, ref, fix)
    assert {p.lora for p in result.report.problems} == {0}
    assert "too large" in result.report.problems[0].problem
    want, got = tensors_of(fix), tensors_of(out)
    assert all(torch.equal(got[k], want[k]) for k in want if "_mlp_" in k)


# precision -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [(Precision.FP16, "F16"), (Precision.BF16, "BF16"), (Precision.FP32, "F32")],
)
def test_the_precision_asked_for_is_the_one_of_the_matrices(
    tmp_path: Path, precision: Precision, dtype: str
) -> None:
    ref, fix = files(tmp_path, alpha=1.0)
    result, out = run_fix(tmp_path, ref, fix, precision=precision)
    header = read_header(out)
    assert {i.dtype for k, i in header.tensors.items() if not k.endswith(".alpha")} == {dtype}
    assert {i.dtype for k, i in header.tensors.items() if k.endswith(".alpha")} == {"F32"}
    assert result.report.precision == precision.value
    assert result.recipe.precision == precision.value


def test_the_default_precision_is_the_one_of_the_fixed_lora(tmp_path: Path) -> None:
    ref = make_lora(tmp_path, "ref.safetensors", dtype="F32", seed=1)
    fix = make_lora(tmp_path, "fix.safetensors", dtype="BF16", seed=2)
    result, out = run_fix(tmp_path, ref, fix)
    dtypes = {i.dtype for k, i in read_header(out).tensors.items() if not k.endswith(".alpha")}
    assert dtypes == {"BF16"} and result.report.precision == "bf16"
    assert result.recipe.precision == "keep"
    other = {i.dtype for k, i in read_header(fix).tensors.items() if k.endswith(".alpha")}
    assert {i.dtype for k, i in read_header(out).tensors.items() if k.endswith(".alpha")} == other


def test_the_after_numbers_are_measured_on_what_is_written(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    result, out = run_fix(tmp_path, ref, fix, precision=Precision.FP16)
    want = only_pair(run_paths(ref, out)).total
    assert result.report.total.after.cosine == pytest.approx(want.cosine, abs=1e-9)
    assert result.report.total.after.strength_ratio == pytest.approx(want.strength_ratio, rel=1e-9)
    exact = run_fix(tmp_path, ref, fix, name="exact.safetensors")[0].report.total.after.cosine
    assert exact is not None and want.cosine is not None and abs(want.cosine) > abs(exact)


def test_the_rounding_is_told_when_it_moves_the_cosine_away_from_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, fix = files(tmp_path)
    plain = run_fix(tmp_path, ref, fix, name="a.safetensors", precision=Precision.BF16)[0]
    assert Code.FIX_ROUNDING not in codes(plain.report)  # under the real limit
    monkeypatch.setattr("anima_merger.core.compat_fix_findings.ROUNDING_COSINE_TOLERANCE", 1e-9)
    result, _ = run_fix(tmp_path, ref, fix, name="b.safetensors", precision=Precision.BF16)
    text = finding_text(result.report, Code.FIX_ROUNDING)
    assert "after rounding to bf16 the cosine of the two LoRAs is " in text and "not 0" in text
    assert "Write the fixed LoRA in fp32 to keep the cosine at 0" in text
    exact, _ = run_fix(tmp_path, ref, fix, name="c.safetensors", precision=Precision.FP32)
    assert Code.FIX_ROUNDING not in codes(exact.report)  # float32 holds the zero
    partial, _ = run_fix(
        tmp_path, ref, fix, name="d.safetensors", precision=Precision.BF16, amount=0.5
    )
    assert Code.FIX_ROUNDING not in codes(partial.report)


def test_values_rounded_to_zero_are_told(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", scaled(random_fn(2), 1e-12), only=SMALL)
    result, _ = run_fix(tmp_path, ref, fix, precision=Precision.FP16)
    assert "rounded to zero" in finding_text(result.report, Code.FIX_PRECISION_LOSS)


# the recipe and the metadata ----------------------------------------------------------------


def test_the_recipe_is_in_the_file_with_the_hashes_of_both_sources(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    result, out = run_fix(
        tmp_path, ref, fix, amount=0.33, directions=4, blocks={2, 0}, side="input"
    )
    recipe = read_lora_fix_recipe(read_header(out))
    assert recipe == result.recipe
    assert recipe is not None
    assert recipe.reference.sha256 == hashlib.sha256(ref.read_bytes()).hexdigest()
    assert recipe.fix.sha256 == hashlib.sha256(fix.read_bytes()).hexdigest()
    assert (recipe.amount, recipe.directions, recipe.blocks) == (0.33, 4, (0, 2))
    assert recipe.side == "input"
    assert (
        recipe.reference.file_name == "ref.safetensors"
        and recipe.fix.file_name == "fix.safetensors"
    )
    assert (
        recipe.target_blocks == 28 and recipe.precision == "keep" and recipe.method == "projection"
    )


def test_the_recipe_has_no_hashes_when_they_are_turned_off(tmp_path: Path) -> None:
    ref, fix = files(tmp_path)
    result, _ = run_fix(tmp_path, ref, fix, hash_sources=False)
    assert result.recipe.reference.sha256 is None and result.recipe.fix.sha256 is None


def test_the_metadata_of_the_fixed_lora_is_kept_without_what_the_fix_makes_false(
    tmp_path: Path,
) -> None:
    meta = {
        "ss_tag_frequency": '{"d":{"cat":3}}',
        "sshs_model_hash": "abc",
        "ss_output_name": "fixed",
    }
    ref = factors_lora(
        tmp_path, "ref.safetensors", random_fn(1), only=SMALL, metadata={"ss_output_name": "ref"}
    )
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL, metadata=meta)
    _, out = run_fix(tmp_path, ref, fix)
    written = read_header(out).metadata
    assert written["ss_tag_frequency"] == meta["ss_tag_frequency"]
    assert written["ss_output_name"] == "fixed" and "sshs_model_hash" not in written
    assert RECIPE_KEY in written
    _, minimal = run_fix(tmp_path, ref, fix, name="m.safetensors", metadata=MetadataMode.MINIMAL)
    assert "ss_output_name" not in read_header(minimal).metadata
    _, everything = run_fix(tmp_path, ref, fix, name="e.safetensors", metadata="all")
    assert read_header(everything).metadata["lora1.ss_output_name"] == "fixed"
    assert read_header(everything).metadata["lora2.ss_output_name"] == "ref"


def test_a_problem_in_a_module_only_the_reference_has_is_listed(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=first_blocks(4))
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL)
    poke_f32(ref, "lora_unet_blocks_3_mlp_layer1.lora_down.weight", 0, float("nan"))
    result, _ = run_fix(tmp_path, ref, fix)
    (problem,) = result.report.problems
    assert (problem.lora, problem.module) == (0, "blocks.3.mlp.layer1")
    assert result.report.counts.left_out_problem == 0


def test_no_change_because_the_reference_has_no_update_is_said(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", scaled(random_fn(1), 0.0), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL)
    result, out = run_fix(tmp_path, ref, fix)
    assert result.report.counts.corrected == 0 and not result.report.changed
    assert "reference has no update" in finding_text(result.report, Code.FIX_NOTHING_CHANGED)
    assert all(torch.equal(tensors_of(out)[k], v) for k, v in tensors_of(fix).items())


def test_a_module_too_large_to_measure_is_copied_in_another_precision(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL)

    def huge(module):  # type: ignore[no-untyped-def]
        down, up = random_fn(2)(module)
        return down * 1e38, up * 1e38

    fix = factors_lora(tmp_path, "fix.safetensors", huge, only=SMALL)
    result, _ = run_fix(tmp_path, ref, fix, precision=Precision.BF16)
    assert {p.lora for p in result.report.problems} == {1}
    assert result.report.counts.left_out_problem == 30
