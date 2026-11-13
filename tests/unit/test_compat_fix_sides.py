"""The two sides of the conflict fix on LoRAs of realistic sizes: the "same seed" case, ranks and
alphas that differ, matrices of mixed types, the determinism of the file and the sources that are
never changed."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from anima_merger.core.compat_fix_findings import same_initialisation_findings
from anima_merger.core.compat_fix_thresholds import SAME_INIT_CHANCE_RATIO, SAME_INIT_MIN_SHARE
from anima_merger.core.io import read_header
from anima_merger.core.safety_types import Code, Reliability
from tests.unit.compat_fix_helpers import (
    codes,
    dense,
    finding_text,
    inner,
    projected,
    run_fix,
    shared_down_fn,
    tensors_of,
    wide_lora,
)
from tests.unit.compat_helpers import random_fn
from tests.unit.conversion_helpers import reference_tensors

SIDES = ["output", "input"]
TOLERANCE = 1e-5
PATH = Path("/a/fix.safetensors")


def relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).abs().max()) / max(float(want.abs().max()), 1e-12)


# realistic sizes, different ranks and alphas ----------------------------------------------------


@pytest.mark.parametrize("side", SIDES)
def test_wide_modules_ranks_and_alphas_that_differ_give_the_dense_projection(
    tmp_path: Path, side: str
) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", random_fn(1, rank=16), alpha=8.0)
    fix = wide_lora(tmp_path, "fix.safetensors", random_fn(2, rank=32), alpha=24.0)
    result, out = run_fix(tmp_path, ref, fix, side=side)
    reference, before, got = dense(ref), dense(fix), dense(out)
    assert len(before) == 20 and result.report.counts.corrected == 20
    for module, update in before.items():
        want = projected(update, reference[module], 1.0, None, side)
        assert relative(got[module], want) <= TOLERANCE, module
        scale = float(got[module].norm() * reference[module].norm())
        assert abs(inner(got[module], reference[module])) <= 1e-6 * scale, module
    assert result.report.total.after.cosine == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("side", SIDES)
def test_a_partial_amount_and_a_few_directions_on_wide_modules(tmp_path: Path, side: str) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", random_fn(3, rank=24), alpha=6.0)
    fix = wide_lora(tmp_path, "fix.safetensors", random_fn(4, rank=20), alpha=40.0)
    _, out = run_fix(tmp_path, ref, fix, side=side, amount=0.4, directions=5)
    reference, before, got = dense(ref), dense(fix), dense(out)
    for module, update in before.items():
        want = projected(update, reference[module], 0.4, 5, side)
        assert relative(got[module], want) <= TOLERANCE, module


# the same seed: the input side erases, the output side does not ------------------------------


def same_seed_pair(folder: Path) -> tuple[Path, Path]:
    ref = wide_lora(folder, "ref.safetensors", shared_down_fn(up_seed=1))
    fix = wide_lora(folder, "fix.safetensors", shared_down_fn(up_seed=2))
    return ref, fix


def test_the_input_side_warns_that_a_shared_start_would_be_erased(tmp_path: Path) -> None:
    ref, fix = same_seed_pair(tmp_path)
    report = run_fix(tmp_path, ref, fix, side="input")[0].report
    (found,) = [f for f in report.findings if f.code is Code.FIX_SAME_INITIALISATION]
    assert found.reliability is Reliability.PROBABLE
    assert "of the energy of the down matrices of this LoRA lies in the input directions" in (
        found.message
    )
    assert "same starting point" in found.message and "same seed" in found.message
    assert "for that reason alone" not in found.message
    assert "Use the output side (the default)" in found.message
    assert report.input_share is not None and report.input_chance is not None
    assert report.input_share > 0.9 and report.input_chance < 0.1
    assert report.total.remaining is not None and report.total.remaining < 0.4
    assert Code.FIX_MOSTLY_ERASED in codes(report)
    assert "Try the output side" in finding_text(report, Code.FIX_MOSTLY_ERASED)


def test_the_output_side_keeps_most_of_the_lora_and_does_not_warn(tmp_path: Path) -> None:
    ref, fix = same_seed_pair(tmp_path)
    output = run_fix(tmp_path, ref, fix, side="output", name="o.safetensors")[0].report
    inner_side = run_fix(tmp_path, ref, fix, side="input", name="i.safetensors")[0].report
    assert Code.FIX_SAME_INITIALISATION not in codes(output)
    assert Code.FIX_MOSTLY_ERASED not in codes(output)
    assert output.input_share is None and output.input_chance is None
    assert output.total.remaining is not None and inner_side.total.remaining is not None
    assert output.total.remaining > 0.9 > 0.4 > inner_side.total.remaining


def test_unrelated_loras_give_no_same_seed_warning_on_the_input_side(tmp_path: Path) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", random_fn(1, rank=4))
    fix = wide_lora(tmp_path, "fix.safetensors", random_fn(2, rank=4))
    report = run_fix(tmp_path, ref, fix, side="input")[0].report
    assert Code.FIX_SAME_INITIALISATION not in codes(report)
    assert report.input_share is not None and report.input_chance is not None
    assert report.input_share < 5 * report.input_chance


def test_the_limits_of_the_same_seed_warning_are_the_named_thresholds() -> None:
    assert (SAME_INIT_MIN_SHARE, SAME_INIT_CHANCE_RATIO) == (0.5, 5.0)
    found = same_initialisation_findings(PATH, SAME_INIT_MIN_SHARE, 0.1, None)
    assert [f.code for f in found] == [Code.FIX_SAME_INITIALISATION]
    just_under = SAME_INIT_MIN_SHARE - 0.001
    assert (
        same_initialisation_findings(PATH, just_under, 0.001, None) == ()
    )  # far above chance, but low
    assert (
        same_initialisation_findings(PATH, 0.6, 0.12 + 0.001, None) == ()
    )  # high, but near chance
    assert same_initialisation_findings(PATH, None, None, 0.3) == ()
    assert same_initialisation_findings(PATH, 0.9, None, 0.3) == ()


# the sharing: directions above the rank, modules of different widths -----------------------


def expected_sharing(reference: Path, fix: Path, count: int | None) -> tuple[float, float]:
    """(share, chance) of the `down` energy of `fix` inside the top `count` input directions of
    `reference`, over all the modules (dense oracle, float64)."""
    downs = tensors_of(fix)
    shared = total = chance = 0.0
    for module, update in dense(reference).items():
        _, singular, vh = torch.linalg.svd(update, full_matrices=False)
        kept = int((singular > 1e-6 * singular[0]).sum())
        kept = kept if count is None else min(kept, count)
        down = downs[f"lora_unet_{module.replace('.', '_')}.lora_down.weight"].double()
        energy = float(down.square().sum())
        total += energy
        shared += float((down @ vh[:kept].T.double()).square().sum())
        chance += energy * kept / down.shape[1]
    return shared / total, chance / total


def test_directions_above_the_rank_of_the_reference_count_only_its_own_directions(
    tmp_path: Path,
) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", shared_down_fn(up_seed=1, rank=2), blocks=1)
    fix = wide_lora(tmp_path, "fix.safetensors", shared_down_fn(up_seed=2, rank=4), blocks=1)
    every, out_every = run_fix(tmp_path, ref, fix, side="input", name="a.safetensors")
    many, out_many = run_fix(
        tmp_path, ref, fix, side="input", directions=1000, name="b.safetensors"
    )
    assert many.report.input_share == every.report.input_share
    assert many.report.input_chance == every.report.input_chance
    by_all, by_many = tensors_of(out_every), tensors_of(out_many)
    assert by_all.keys() == by_many.keys()
    assert all(torch.equal(v, by_all[k]) for k, v in by_many.items())
    share, chance = expected_sharing(ref, fix, 1000)
    assert many.report.input_share == pytest.approx(share, rel=1e-6)
    assert many.report.input_chance == pytest.approx(chance, rel=1e-6)
    # the chance is the rank of the reference over the width, not the 1000 asked for
    assert chance < 0.05


def test_a_few_directions_give_their_own_sharing_and_chance(tmp_path: Path) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", shared_down_fn(up_seed=1, rank=4), blocks=1)
    fix = wide_lora(tmp_path, "fix.safetensors", shared_down_fn(up_seed=2, rank=4), blocks=1)
    report = run_fix(tmp_path, ref, fix, side="input", directions=2)[0].report
    share, chance = expected_sharing(ref, fix, 2)
    assert report.input_share == pytest.approx(share, rel=1e-6)
    assert report.input_chance == pytest.approx(chance, rel=1e-6)


def test_the_sharing_is_added_over_modules_of_different_input_widths(tmp_path: Path) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", shared_down_fn(up_seed=1, rank=4), blocks=1)
    fix = wide_lora(tmp_path, "fix.safetensors", shared_down_fn(up_seed=2, rank=4), blocks=1)
    widths = {t.shape[1] for k, t in tensors_of(fix).items() if k.endswith(".lora_down.weight")}
    assert len(widths) >= 2
    report = run_fix(tmp_path, ref, fix, side="input")[0].report
    share, chance = expected_sharing(ref, fix, None)
    assert report.input_share == pytest.approx(share, rel=1e-6)
    assert report.input_chance == pytest.approx(chance, rel=1e-6)
    # the chance is the energy-weighted ratio rank / width: neither the plain mean of the ratios
    # nor the ratio of the means
    assert chance != pytest.approx(4 / min(widths), rel=1e-2)
    assert chance != pytest.approx(4 / max(widths), rel=1e-2)


# mixed types, determinism, sources ----------------------------------------------------------


def mixed_types(source: Path, target: Path) -> Path:
    """A copy of `source` with the matrices of block 0 in bf16 and those of block 1 in fp16."""
    changed: dict[str, torch.Tensor] = {}
    for key, tensor in reference_tensors(source).items():
        if key.endswith(".alpha"):
            changed[key] = tensor
        elif "_blocks_0_" in key:
            changed[key] = tensor.to(torch.bfloat16)
        else:
            changed[key] = tensor.to(torch.float16)
    save_file(changed, str(target), metadata={"format": "pt"})
    return target


@pytest.mark.parametrize("side", SIDES)
def test_matrices_of_mixed_types_are_written_in_the_type_of_the_first(
    tmp_path: Path, side: str
) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", random_fn(1, rank=4), blocks=2)
    plain = wide_lora(tmp_path, "plain.safetensors", random_fn(2, rank=4), blocks=2)
    fix = mixed_types(plain, tmp_path / "fix.safetensors")
    header = read_header(fix)
    kinds = {i.dtype for k, i in header.tensors.items() if not k.endswith(".alpha")}
    assert kinds == {"BF16", "F16"}
    result, out = run_fix(tmp_path, ref, fix, side=side)
    written = {i.dtype for k, i in read_header(out).tensors.items() if not k.endswith(".alpha")}
    first_up = next(k for k in read_header(fix).tensors if k.endswith(".lora_up.weight"))
    assert written == {header.tensors[first_up].dtype} == {"BF16"}
    assert result.report.precision == "bf16"


def test_the_copy_of_a_module_in_another_type_is_said_to_be_converted(tmp_path: Path) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", random_fn(1, rank=4), blocks=2)
    plain = wide_lora(tmp_path, "plain.safetensors", random_fn(2, rank=4), blocks=2)
    fix = mixed_types(plain, tmp_path / "fix.safetensors")
    result, out = run_fix(tmp_path, ref, fix, blocks={0})  # block 1, in fp16, is only copied
    assert {i.dtype for k, i in read_header(out).tensors.items() if "_blocks_1_" in k} >= {"BF16"}
    text = finding_text(result.report, Code.FIX_COPIED_OUTSIDE_BLOCKS)
    assert "copied (converted if the precision is different)" in text


@pytest.mark.parametrize("side", SIDES)
def test_the_same_inputs_give_the_same_bytes(tmp_path: Path, side: str) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", random_fn(1, rank=8), blocks=1)
    fix = wide_lora(tmp_path, "fix.safetensors", random_fn(2, rank=8), blocks=1)
    first = run_fix(tmp_path, ref, fix, name="a.safetensors", side=side, amount=0.7)[1]
    second = run_fix(tmp_path, ref, fix, name="b.safetensors", side=side, amount=0.7)[1]
    assert first.read_bytes() == second.read_bytes()
    other = run_fix(tmp_path, ref, fix, name="c.safetensors", side=side, amount=0.6)[1]
    assert other.read_bytes() != first.read_bytes()


@pytest.mark.parametrize("side", SIDES)
def test_the_reference_and_the_fixed_lora_are_never_changed(tmp_path: Path, side: str) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", random_fn(1, rank=8), blocks=1)
    fix = wide_lora(tmp_path, "fix.safetensors", random_fn(2, rank=8), blocks=1)
    before = (ref.read_bytes(), fix.read_bytes())
    run_fix(tmp_path, ref, fix, side=side)
    assert (ref.read_bytes(), fix.read_bytes()) == before
    assert tensors_of(ref).keys() == tensors_of(fix).keys()
