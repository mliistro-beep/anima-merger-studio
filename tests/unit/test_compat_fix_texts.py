"""The texts of the conflict fix findings that depend on the case: what happens to the overlap,
the same initialisation, and what is measured on a few real LoRAs (written once)."""

from pathlib import Path

import pytest

from anima_merger.core.compat_fix_errors import InvalidCompatFixRequest
from anima_merger.core.compat_fix_findings import (
    overlap_finding,
    remaining_findings,
    same_initialisation_findings,
)
from anima_merger.core.compat_fix_thresholds import SAME_SEED_MEASURE
from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import Code, Finding, Level, Reliability
from tests.unit.compat_fix_helpers import (
    codes,
    first_blocks,
    fix_request,
    run_fix,
    shared_down_fn,
    two_loras,
    wide_lora,
)

SMALL = first_blocks(4)
PATH = Path("/a/fix.safetensors")
OVERLAP_CODES = (
    Code.FIX_OVERLAP_REMOVED,
    Code.FIX_OVERLAP_LOWER,
    Code.FIX_OVERLAP_MAY_MOVE,
)


def overlap_of(report_findings: tuple[Finding, ...]) -> Finding:
    (found,) = [f for f in report_findings if f.code in OVERLAP_CODES]
    return found


# the overlap --------------------------------------------------------------------------------


def test_output_side_full_amount_all_directions_takes_the_overlap_to_zero(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    report = run_fix(tmp_path, ref, fix, precision=Precision.FP32)[0].report
    before, after = report.total.before.overlap, report.total.after.overlap
    assert before is not None and after is not None
    assert before > 0.05
    assert after < 1e-6


def test_the_full_output_fix_says_the_overlap_goes_to_about_zero_and_is_certain(
    tmp_path: Path,
) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    found = overlap_of(run_fix(tmp_path, ref, fix)[0].report.findings)
    assert found.code is Code.FIX_OVERLAP_REMOVED
    assert found.reliability is Reliability.CERTAIN and found.level is Level.WARNING
    assert "changes only the up matrices" in found.message
    assert "goes to about 0" in found.message
    assert "orthogonal to the output directions of the reference" in found.message
    assert "rounding of the output precision" in found.message
    assert "the one measured on the written file" in found.message
    assert "Measure the pair again with the compat command" in found.message
    assert "up or down" not in found.message


@pytest.mark.parametrize(
    "options", [{"amount": 0.5}, {"directions": 2}, {"amount": 0.3, "directions": 1}]
)
def test_a_partial_output_fix_says_the_overlap_usually_goes_down_and_is_probable(
    tmp_path: Path, options: dict[str, float]
) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    found = overlap_of(run_fix(tmp_path, ref, fix, **options)[0].report.findings)  # type: ignore[arg-type]
    assert found.code is Code.FIX_OVERLAP_LOWER and found.reliability is Reliability.PROBABLE
    assert "changes only the up matrices" in found.message
    assert "usually goes down" in found.message and "not to 0" in found.message
    assert "goes to about 0" not in found.message and "up or down" not in found.message
    assert "the one measured on the file" in found.message


def test_the_partial_text_names_what_limits_the_fix() -> None:
    both = overlap_finding(PATH, "output", 0.25, 4).message
    assert "an amount of 0.25 and only the 4 strongest directions" in both
    assert "only the 4 strongest directions" in overlap_finding(PATH, "output", 1.0, 4).message
    assert "an amount of 0.5" in overlap_finding(PATH, "output", 0.5, "all").message
    assert "strongest directions" not in overlap_finding(PATH, "output", 0.5, "all").message


def test_the_input_side_keeps_the_text_that_the_overlap_can_go_up_or_down(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    found = overlap_of(run_fix(tmp_path, ref, fix, side="input")[0].report.findings)
    assert found.code is Code.FIX_OVERLAP_MAY_MOVE and found.reliability is Reliability.PROBABLE
    assert "changes only the down matrices" in found.message
    assert "can go up or down, over the whole scale" in found.message
    assert "Measure the pair again with the compat command" in found.message


@pytest.mark.parametrize(("amount", "directions"), [(1.0, "all"), (0.5, 3), (1.0, 2)])
def test_the_input_side_text_does_not_depend_on_the_amount(
    amount: float, directions: int | str
) -> None:
    found = overlap_finding(PATH, "input", amount, directions)  # type: ignore[arg-type]
    assert found.code is Code.FIX_OVERLAP_MAY_MOVE


# what is measured on a few real LoRAs, written once -----------------------------------------


def test_the_measure_on_real_loras_is_one_text_with_the_numbers() -> None:
    assert "92-96%" in SAME_SEED_MEASURE and "33-38%" in SAME_SEED_MEASURE
    assert "measured on a few real LoRAs" in SAME_SEED_MEASURE
    assert "same seed" in SAME_SEED_MEASURE


def test_every_message_that_quotes_the_measure_uses_the_same_words(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    with pytest.raises(InvalidCompatFixRequest) as caught:
        fix_request(ref, fix, side="both")
    assert SAME_SEED_MEASURE in str(caught.value)
    (erased,) = remaining_findings(PATH, 0.1, {}, "input")
    assert SAME_SEED_MEASURE in erased.message
    assert "keeps much more" not in erased.message and "same seed as the reference" not in (
        erased.message
    )
    (same,) = same_initialisation_findings(PATH, 0.9, 0.05, 0.1)
    assert SAME_SEED_MEASURE in same.message
    assert erased.reliability is not Reliability.CERTAIN
    assert same.reliability is Reliability.PROBABLE


def test_the_output_side_is_not_told_to_try_the_output_side() -> None:
    (found,) = remaining_findings(PATH, 0.1, {}, "output")
    assert SAME_SEED_MEASURE not in found.message and "Try the output side" not in found.message


def test_little_remains_also_says_the_two_files_may_have_the_same_content() -> None:
    for side in ("output", "input"):
        (found,) = remaining_findings(PATH, 0.1, {}, side)
        assert "or the two files have the same content" in found.message
        assert "two epochs of one training" in found.message


# the same initialisation ------------------------------------------------------------------


def test_the_same_initialisation_text_says_what_is_measured_and_is_careful_about_the_cause() -> (
    None
):
    (found,) = same_initialisation_findings(PATH, 0.86, 0.03, 0.12)
    text = found.message
    assert found.code is Code.FIX_SAME_INITIALISATION and found.reliability is Reliability.PROBABLE
    assert (
        "86% of the energy of the down matrices of this LoRA lies in the input directions" in text
    )
    assert "of the reference, where unrelated LoRAs would have about 3%" in text
    assert "The likely cause is the same starting point (for example the same seed)" in text
    assert "two epochs of one training or the same training data give the same picture" in text
    assert "only 12% of the update of this LoRA remains" in text
    assert "Use the output side (the default)" in text
    assert "not because they learned the same thing" not in text
    assert "for that reason alone" not in text


def test_the_same_initialisation_text_without_a_remaining_share_has_no_number_for_it() -> None:
    (found,) = same_initialisation_findings(PATH, 0.86, 0.03, None)
    assert "remains" not in found.message
    assert "Use the output side (the default)" in found.message


def test_the_same_initialisation_warning_is_given_on_the_input_side_only(tmp_path: Path) -> None:
    ref = wide_lora(tmp_path, "ref.safetensors", shared_down_fn(up_seed=1))
    fix = wide_lora(tmp_path, "fix.safetensors", shared_down_fn(up_seed=2))
    on_input = run_fix(tmp_path, ref, fix, side="input", name="i.safetensors")[0].report
    on_output = run_fix(tmp_path, ref, fix, side="output", name="o.safetensors")[0].report
    assert Code.FIX_SAME_INITIALISATION in codes(on_input)
    assert Code.FIX_SAME_INITIALISATION not in codes(on_output)
    text = next(f.message for f in on_input.findings if f.code is Code.FIX_SAME_INITIALISATION)
    assert total_percent(on_input.total.remaining) in text


def total_percent(share: float | None) -> str:
    assert share is not None
    return f"only {share:.0%} of the update of this LoRA remains"
