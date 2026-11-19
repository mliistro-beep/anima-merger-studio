"""The Compatibility page without Qt: its form checks, the check of real (tiny) LoRAs, the rows a
suggestion sends to the Merge LoRA page, the saved JSON and CSV, and the words of the map."""

import json
from pathlib import Path

import pytest

from anima_merger.core.compat_types import Light
from anima_merger.core.jobs import Cancelled
from anima_merger.i18n import set_language
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_form import (
    CompatForm,
    duplicate_notes,
    generation_notes,
    hidden_note,
    validate_form,
)
from anima_merger.viewmodel.compat_run import (
    check_loras,
    dropped_loras,
    light_text,
    merge_rows,
    save_csv,
    save_json,
)
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.progress_box import ProgressBox
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.compat_cli_helpers import collide_in, lora_pair_same, lora_pair_unrelated
from tests.unit.compat_helpers import factors_lora

FACTS = FileFacts(True, 28, lora_format="kohya")


def rows(*paths: Path) -> tuple[BakeLoraRow, ...]:
    return tuple(BakeLoraRow(str(path)) for path in paths)


def texts(problems: tuple[object, ...]) -> list[str]:
    return [problem.text for problem in problems]  # type: ignore[attr-defined]


def fields(problems: tuple[object, ...]) -> list[str]:
    return [problem.field for problem in problems]  # type: ignore[attr-defined]


# -- the form -----------------------------------------------------------------------------------


def test_fewer_than_two_loras_and_more_than_eight_are_refused(tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)

    one = validate_form(CompatForm(rows(a)), [28], [FACTS], None)
    nine = validate_form(CompatForm(rows(*[a] * 9)), [28] * 9, [FACTS] * 9, None)

    assert texts(one) == ["Add at least 2 LoRAs: the check measures them against each other."]
    assert fields(nine) == ["loras"] and "at most 8" in texts(nine)[0]
    assert validate_form(CompatForm(rows(a, b)), [28, 28], [FACTS, FACTS], None) == ()


def test_a_row_without_a_file_a_bad_strength_and_a_bad_generation_are_told(
    tmp_path: Path,
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    form = CompatForm(
        (BakeLoraRow(str(a), strength="x"), BakeLoraRow(str(b), source_blocks="30"), BakeLoraRow())
    )

    problems = validate_form(form, [28, 28, None], [FACTS, FACTS, None], None)

    assert fields(problems) == ["lora-0-strength", "lora-1-source-blocks", "lora-2"]


def test_weights_are_checked_for_the_generation_the_loras_are_measured_on(tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    form = CompatForm((BakeLoraRow(str(a), weights="blocks.30=0"), BakeLoraRow(str(b))))
    grown = CompatForm(
        (BakeLoraRow(str(a), weights="blocks.30=0"), BakeLoraRow(str(b), source_blocks="40"))
    )

    wrong = validate_form(form, [28, 28], [FACTS, FACTS], None)

    assert fields(wrong) == ["lora-0-weights"]
    assert validate_form(grown, [28, 28], [FACTS, FACTS], None) == ()
    too_small = CompatForm(
        (BakeLoraRow(str(a), weights="blocks.0-27=0,global=1"), BakeLoraRow(str(b)))
    )
    assert validate_form(too_small, [28, 28], [FACTS, FACTS], None) == ()


def test_the_weights_of_a_smaller_lora_name_the_lora_that_decided_the_measure(
    tmp_path: Path,
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    form = CompatForm(
        (BakeLoraRow(str(a), weights="blocks.27=0,global=1"), BakeLoraRow(str(b), "", "", "40"))
    )
    fits_28_only = CompatForm(
        (BakeLoraRow(str(a), weights="1," * 31 + "1"), BakeLoraRow(str(b), "", "", "40"))
    )

    assert validate_form(form, [28, 28], [FACTS, FACTS], None) == ()
    (problem,) = validate_form(fits_28_only, [28, 28], [FACTS, FACTS], None)
    assert "measured on 40 blocks because of LoRA 2 ('two.safetensors')" in problem.text


def test_the_base_must_be_usable_and_of_the_generation_of_the_loras(tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    base = write_checkpoint(tmp_path / "base.safetensors", blocks=28)
    form = CompatForm(rows(a, b), base=str(base))

    assert validate_form(form, [28, 28], [FACTS, FACTS], 28) == ()
    (waiting,) = validate_form(form, [28, 28], [FACTS, FACTS], None)
    (other,) = validate_form(form, [28, 28], [FACTS, FACTS], 40)
    (missing,) = validate_form(
        CompatForm(rows(a, b), base=str(tmp_path / "x.safetensors")), [28, 28], [FACTS, FACTS], None
    )

    assert waiting.field == "base" and "cannot be used yet" in waiting.text
    assert "has 40 blocks, but the LoRAs are measured on 28 blocks" in other.text
    assert missing.text.startswith("The base checkpoint: ")


def test_the_notes_say_duplicates_generations_and_hidden_options(tmp_path: Path) -> None:
    a, _ = lora_pair_unrelated(tmp_path)
    form = CompatForm((BakeLoraRow(str(a)), BakeLoraRow(str(a), "", "blocks.0=0", "40")))

    assert "LoRA 1 and LoRA 2 are the same file" in duplicate_notes(form)[0]
    assert "measured on 40 blocks" in generation_notes(form, [28, 28], [FACTS, FACTS])[0]
    assert generation_notes(CompatForm(rows(a, a)), [28, 28], [FACTS, FACTS]) == ()
    note = hidden_note(form)
    assert "block weights of LoRA 2" in note and "generation of LoRA 2: 40 blocks" in note
    assert hidden_note(CompatForm(rows(a, a))) == ""


# -- the check ----------------------------------------------------------------------------------


def test_two_unrelated_loras_are_green_with_a_report_and_the_maps_of_the_pair(
    tmp_path: Path,
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    box = ProgressBox()

    result = check_loras(rows(a, b), "", progress=box.report, cancel=box.stopped)

    assert result.report.light is Light.GREEN and result.worst == 0
    assert any(line.startswith("Overall") for line in result.lines)
    (pair,) = result.pairs
    assert pair.shares is not None and pair.overlap is not None and pair.problem == ""
    assert pair.label == "LoRA 1 + LoRA 2 (one.safetensors, two.safetensors): green"
    assert box.percent() == 100


def test_strength_weights_and_generation_of_the_rows_reach_the_check(tmp_path: Path) -> None:
    a, b = lora_pair_same(tmp_path)
    plain = check_loras(rows(a, b), "")
    weighted = (BakeLoraRow(str(a), "0.2", "global=0.5", "40"), BakeLoraRow(str(b)))

    result = check_loras(weighted, "")

    assert plain.report.light is Light.RED
    assert result.report.target_blocks == 40
    assert result.report.loras[0].strength == 0.2 and not result.report.loras[0].remapped
    assert result.report.loras[1].remapped  # made for 28, moved to 40 in memory


def test_a_base_of_the_same_generation_is_measured(tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    base = write_checkpoint(tmp_path / "base.safetensors", blocks=28, values="random", seed=3)

    result = check_loras(rows(a, b), str(base))

    assert result.report.base_given
    assert result.report.combined.relative_to_touched_base is not None


def test_a_cancel_stops_the_check(tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    box = ProgressBox()
    box.stop()

    with pytest.raises(Cancelled):
        check_loras(rows(a, b), "", cancel=box.stopped)


def test_a_lora_that_cannot_be_read_names_its_position(tmp_path: Path) -> None:
    from anima_merger.core.errors import AnimaMergerError

    a, _ = lora_pair_unrelated(tmp_path)

    with pytest.raises(AnimaMergerError, match=r"LoRA 2 \(x.safetensors\)"):
        check_loras(rows(a, tmp_path / "x.safetensors"), "")


# -- the suggestions --------------------------------------------------------------------------


def test_a_lower_strength_suggestion_sends_the_rows_with_that_strength(tmp_path: Path) -> None:
    a, b = lora_pair_same(tmp_path)
    measured = (BakeLoraRow(str(a), weights="global=1"), BakeLoraRow(str(b)))
    result = check_loras(measured, "")
    (lower,) = [s for s in result.report.suggestions if s.kind == "lower_strength"]

    sent = merge_rows(result, lower)

    assert sent is not None and sent[lower.lora].strength == f"{lower.strength:g}"
    assert sent[0].weights == "global=1" and sent[0].path == str(a)
    assert result.rows == measured  # the rows measured are not changed


def test_a_limit_blocks_suggestion_sends_the_rows_with_those_weights(tmp_path: Path) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    result = check_loras(rows(a, b), "")
    (limit,) = [s for s in result.report.suggestions if s.kind == "limit_blocks"]
    others = [s for s in result.report.suggestions if s.kind in {"fix_conflict"}]

    sent = merge_rows(result, limit)

    assert sent is not None and sent[limit.lora].weights == limit.weights_text
    assert all(merge_rows(result, s) is None for s in others)


# -- saving and words ---------------------------------------------------------------------------


def test_the_result_is_saved_as_json_and_csv_and_never_over_a_file(tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    result = check_loras(rows(a, b), "")

    written = save_json(result, str(tmp_path / "r.json"))
    table = save_csv(result, str(tmp_path / "r.csv"))

    assert json.loads(written.read_text(encoding="utf-8"))["schema_version"] == 1
    assert table.read_text(encoding="utf-8").count("\n") > 1
    with pytest.raises(Exception, match="exists"):
        save_json(result, str(written))
    with pytest.raises(Exception, match=r"\.csv"):
        save_csv(result, str(tmp_path / "r.txt"))


def test_the_lights_and_the_maps_are_in_the_language_of_the_window(tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    set_language("it")
    try:
        result = check_loras(rows(a, b), "")
        words = [light_text(light) for light in Light]
    finally:
        set_language("en")

    assert words == ["verde", "gialla", "rossa"]
    (pair,) = result.pairs
    assert pair.label.endswith(": luce verde")
    assert pair.shares is not None and pair.shares.title.startswith("Energia per blocco")
    assert pair.overlap is not None and pair.overlap.title.startswith("Sovrapposizione")


def test_the_words_of_the_rows_need_a_real_lora(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "l.safetensors", blocks=28, values="random", seed=4)
    assert check_loras(rows(lora, lora), "").report.pairs


def test_a_pair_whose_maps_cannot_be_drawn_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.heatmap.errors import InvalidHeatmapData

    def broken(*args: object, **kwargs: object) -> object:
        raise InvalidHeatmapData("the result is inconsistent")

    monkeypatch.setattr("anima_merger.viewmodel.compat_run.heatmaps_from_pair", broken)

    (pair,) = check_loras(rows(*lora_pair_unrelated(tmp_path)), "").pairs

    assert pair.shares is None and pair.overlap is None
    assert pair.problem == "the result is inconsistent"


def test_a_suggestion_for_no_lora_of_the_list_sends_nothing(tmp_path: Path) -> None:
    from dataclasses import replace

    a, b = lora_pair_same(tmp_path)
    result = check_loras(rows(a, b), "")
    (lower,) = [s for s in result.report.suggestions if s.kind == "lower_strength"]

    assert merge_rows(result, replace(lower, lora=-1)) is None
    assert merge_rows(result, replace(lower, lora=2)) is None


def test_a_limit_blocks_suggestion_keeps_the_global_weight_of_the_row(tmp_path: Path) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    result = check_loras((BakeLoraRow(str(a)), BakeLoraRow(str(b), weights="global=0.5")), "")
    (limit,) = [s for s in result.report.suggestions if s.kind == "limit_blocks"]

    sent = merge_rows(result, limit)

    assert sent is not None and limit.lora == 1
    assert sent[1].weights == limit.weights_text and "0.5" in sent[1].weights


def test_the_loras_a_hand_over_would_drop_are_named(tmp_path: Path) -> None:
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    other = tmp_path / "other.safetensors"
    sent = (BakeLoraRow(str(a)), BakeLoraRow(str(b)))

    assert dropped_loras((BakeLoraRow(), BakeLoraRow()), sent) == ()
    assert dropped_loras((BakeLoraRow(str(b)), BakeLoraRow(str(a), "0.3")), sent) == ()
    assert dropped_loras((BakeLoraRow(str(other)), BakeLoraRow(str(a))), sent) == (
        "other.safetensors",
    )
