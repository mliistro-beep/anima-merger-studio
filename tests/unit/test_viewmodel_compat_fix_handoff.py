"""The hand-over between the Compatibility page and the Fix conflict page."""

from pathlib import Path

import pytest

from anima_merger.core.compat_types import Suggestion
from anima_merger.core.safety_types import Reliability
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_form import CompatFixForm
from anima_merger.viewmodel.compat_fix_handoff import (
    FixPair,
    apply_pair,
    check_again_rows,
    fix_pair,
    handoff_note,
    replaced_files,
)


def suggestion(kind: str = "fix_conflict", lora: int = 1, other: int = 0) -> Suggestion:
    return Suggestion(kind, lora, other, "text", Reliability.TO_VERIFY)


ROWS = (
    BakeLoraRow("/m/a.safetensors", strength="0.8", weights="global=0.5", source_blocks="28"),
    BakeLoraRow("/m/b.safetensors", strength="0.6"),
    BakeLoraRow("/m/c.safetensors"),
)


def test_the_fix_suggestion_gives_the_reference_and_the_lora_to_fix() -> None:
    pair = fix_pair(ROWS, suggestion(lora=1, other=0))

    assert pair == FixPair("/m/a.safetensors", "28", "/m/b.safetensors", "")


def test_strengths_and_weights_are_not_carried() -> None:
    pair = fix_pair(ROWS, suggestion(lora=0, other=2))

    assert pair == FixPair("/m/c.safetensors", "", "/m/a.safetensors", "28")


@pytest.mark.parametrize(
    "wrong",
    [
        suggestion("lower_strength"),
        suggestion(lora=3),
        suggestion(other=-1),
        suggestion(lora=1, other=1),
    ],
)
def test_other_suggestions_or_rows_not_in_the_list_give_nothing(wrong: Suggestion) -> None:
    assert fix_pair(ROWS, wrong) is None


def test_a_row_without_a_file_gives_nothing() -> None:
    assert fix_pair((BakeLoraRow(""), BakeLoraRow("/m/b")), suggestion()) is None


def test_applying_keeps_every_other_choice(tmp_path: Path) -> None:
    form = CompatFixForm(reference="old", out="/o/x.safetensors", amount="0.33", blocks="1-2")
    pair = FixPair("/m/a.safetensors", "28", "/m/b.safetensors", "40")

    filled = apply_pair(form, pair)

    assert (filled.reference, filled.reference_blocks) == ("/m/a.safetensors", "28")
    assert (filled.fix, filled.fix_blocks) == ("/m/b.safetensors", "40")
    assert (filled.out, filled.amount, filled.blocks) == (form.out, "0.33", "1-2")


def test_the_files_a_hand_over_would_replace_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pair = FixPair(str(tmp_path / "a.safetensors"), "", str(tmp_path / "b.safetensors"), "")

    assert replaced_files(CompatFixForm(), pair) == ()
    assert replaced_files(CompatFixForm(reference="a.safetensors", fix=" "), pair) == ()
    assert replaced_files(CompatFixForm(reference="x.safetensors", fix="b.safetensors"), pair) == (
        "x.safetensors",
    )
    swapped = CompatFixForm(reference="b.safetensors", fix="a.safetensors")
    assert replaced_files(swapped, pair) == ("b.safetensors", "a.safetensors")


def test_the_note_says_the_fix_works_at_strength_1() -> None:
    note = handoff_note(FixPair("/m/a.safetensors", "", "/m/b.safetensors", ""))

    assert "'b.safetensors'" in note and "'a.safetensors'" in note
    assert "strength 1" in note and "not carried" in note


def test_check_again_measures_the_reference_with_the_new_lora() -> None:
    form = CompatFixForm(reference="/m/a.safetensors", reference_blocks="28", fix_blocks="40")

    rows = check_again_rows(form, Path("/o/new.safetensors"))

    assert rows == (
        BakeLoraRow("/m/a.safetensors", source_blocks="28"),
        BakeLoraRow("/o/new.safetensors", source_blocks="40"),
    )


@pytest.mark.parametrize("typed", ["41", "x", " 40"])
def test_a_generation_the_page_cannot_show_becomes_automatic(typed: str) -> None:
    pair = FixPair("/m/a.safetensors", typed, "/m/b.safetensors", "52")

    filled = apply_pair(CompatFixForm(reference_blocks="28", fix_blocks="28"), pair)

    assert (filled.reference_blocks, filled.fix_blocks) == ("", "52")


@pytest.mark.parametrize(("blocks", "measured"), [("", 28), ("40", 40)])
def test_check_again_measures_the_new_lora_on_the_generation_of_the_fix(
    tmp_path: Path, blocks: str, measured: int
) -> None:
    from anima_merger.viewmodel.compat_run import check_loras
    from tests.unit.compat_fix_helpers import run_fix, two_loras

    reference, fix = two_loras(tmp_path)
    given = int(blocks) if blocks else None
    written = run_fix(
        tmp_path, reference, fix, reference_source_blocks=given, fix_source_blocks=given
    )[1]
    form = CompatFixForm(reference=str(reference), reference_blocks=blocks, fix_blocks=blocks)

    result = check_loras(check_again_rows(form, written), "")

    assert result.report.target_blocks == measured
    assert [item.made_for_blocks for item in result.report.loras] == [measured, measured]
