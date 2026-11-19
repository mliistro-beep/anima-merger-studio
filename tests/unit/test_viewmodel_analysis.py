"""The Analysis page without Qt: its form checks, the analysis and the comparison of real (tiny)
files, the saved JSON and CSV, the heat map words, and the progress box."""

import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.inspect import FileKind
from anima_merger.core.jobs import Cancelled
from anima_merger.i18n import set_language
from anima_merger.viewmodel.analysis_form import (
    AnalysisForm,
    AnalysisMode,
    hidden_note,
    made_for,
    validate_form,
)
from anima_merger.viewmodel.analysis_run import (
    AnalysisRefused,
    analyze_file,
    compare_files,
    save_csv,
    save_json,
)
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.progress_box import ProgressBox
from tests.st_files import write_raw
from tests.synthetic import write_checkpoint, write_lora

LORA_FACTS = FileFacts(True, 28, lora_format="kohya")
CHECKPOINT_FACTS = FileFacts(False, 28, prefix="net.", float_dtypes=("BF16",))


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    return {
        "base": write_checkpoint(tmp_path / "a.safetensors", blocks=28, values="random", seed=1),
        "other": write_checkpoint(tmp_path / "b.safetensors", blocks=28, values="random", seed=7),
        "forty": write_checkpoint(tmp_path / "c.safetensors", blocks=40, values="random", seed=3),
        "lora": write_lora(tmp_path / "l.safetensors", blocks=28, fmt="kohya"),
    }


def fields(problems: tuple[object, ...]) -> list[str]:
    return [problem.field for problem in problems]  # type: ignore[attr-defined]


# -- the form -----------------------------------------------------------------------------------


def test_an_empty_form_asks_for_the_file_of_its_mode() -> None:
    assert [p.text for p in validate_form(AnalysisForm(), None, None, None)] == [
        "Choose the checkpoint or LoRA to analyze."
    ]
    compare = validate_form(AnalysisForm(mode=AnalysisMode.COMPARE), None, None, None)
    assert [p.text for p in compare] == ["Choose checkpoint A.", "Choose checkpoint B."]


def test_a_good_file_and_a_good_pair_have_no_problem(files: dict[str, Path]) -> None:
    form = AnalysisForm(file=str(files["lora"]), a=str(files["base"]), b=str(files["other"]))

    assert validate_form(form, LORA_FACTS, None, None) == ()
    assert validate_form(replace(form, mode=AnalysisMode.COMPARE), None, 28, 40) == ()


def test_a_missing_file_and_a_checkpoint_not_read_yet_are_told(
    files: dict[str, Path], tmp_path: Path
) -> None:
    missing = validate_form(AnalysisForm(file=str(tmp_path / "x.safetensors")), None, None, None)
    pair = AnalysisForm(mode=AnalysisMode.COMPARE, a=str(files["base"]), b=str(files["other"]))

    assert fields(missing) == ["file"] and missing[0].text.startswith("The file to analyze: ")
    waiting = validate_form(pair, None, 28, None)
    assert fields(waiting) == ["b"] and waiting[0].text.startswith("Checkpoint B cannot be used")


@pytest.mark.parametrize(
    ("source_blocks", "facts", "words"),
    [
        ("30", LORA_FACTS, "must be 28, 40 or 52 blocks, or Automatic, and '30' is not"),
        ("40", CHECKPOINT_FACTS, "This file is a checkpoint"),
        ("28", FileFacts(True, 40, lora_format="kohya"), "cannot be made for 28"),
    ],
)
def test_the_generation_a_lora_was_made_for_is_checked(
    files: dict[str, Path], source_blocks: str, facts: FileFacts, words: str
) -> None:
    form = AnalysisForm(file=str(files["lora"]), source_blocks=source_blocks)

    problems = validate_form(form, facts, None, None)

    assert fields(problems) == ["source-blocks"] and words in problems[0].text


def test_a_generation_the_lora_can_have_is_fine(files: dict[str, Path]) -> None:
    form = AnalysisForm(file=str(files["lora"]), source_blocks="40")

    assert validate_form(form, LORA_FACTS, None, None) == ()


def test_made_for_reads_a_generation_or_automatic() -> None:
    assert made_for("") is None and made_for(" 40 ") == 40
    for text in ("30", "x", "9" * 40):
        with pytest.raises(ValueError):
            made_for(text)


def test_the_hidden_note_lists_the_advanced_options_of_the_first_mode() -> None:
    form = AnalysisForm(header_only=True, source_blocks="40")

    note = hidden_note(form)

    assert "only the header is read" in note and "made for: 40 blocks" in note
    assert hidden_note(AnalysisForm()) == ""
    assert hidden_note(replace(form, mode=AnalysisMode.COMPARE)) == ""


# -- the analysis --------------------------------------------------------------------------------


def test_a_checkpoint_is_analyzed_with_its_map(files: dict[str, Path]) -> None:
    box = ProgressBox()

    result = analyze_file(str(files["base"]), progress=box.report, cancel=box.stopped)

    assert result.kind == "checkpoint" and result.problem == ""
    assert any("28" in line for line in result.lines)
    assert result.heatmap is not None and result.heatmap.blocks == 28 and result.no_map == ""
    assert box.percent() == 100


def test_a_lora_is_analyzed_and_header_only_has_no_map(files: dict[str, Path]) -> None:
    full = analyze_file(str(files["lora"]))
    header = analyze_file(str(files["lora"]), header_only=True)

    assert full.kind == "lora" and full.heatmap is not None
    assert header.heatmap is None and "the weights were not read" in header.no_map
    given = analyze_file(str(files["lora"]), source_blocks=40)
    assert any("40" in line for line in given.lines)


def test_a_file_that_is_neither_is_refused_with_what_it_is(tmp_path: Path) -> None:
    from anima_merger.core.errors import AnimaMergerError
    from tests.st_files import write_safetensors

    broken = write_raw(tmp_path / "x.safetensors", b"not a header")
    vae = write_safetensors(tmp_path / "vae.safetensors", {"decoder.conv.weight": ("F32", (2, 2))})

    with pytest.raises(AnimaMergerError):
        analyze_file(str(broken))
    with pytest.raises(AnalysisRefused) as caught:
        analyze_file(str(vae))
    assert "vae.safetensors" in str(caught.value)


def test_a_checkpoint_with_a_generation_for_a_lora_is_refused(files: dict[str, Path]) -> None:
    with pytest.raises(AnalysisRefused, match="Set Made for back to Automatic"):
        analyze_file(str(files["base"]), source_blocks=28)


def _report_as(monkeypatch: pytest.MonkeyPatch, kind: FileKind) -> None:
    """Make the header say `kind`: the analysis then disagrees with it, and wins."""
    from dataclasses import replace as replace_report

    from anima_merger.core.inspect import classify_header

    monkeypatch.setattr(
        "anima_merger.viewmodel.analysis_run.classify_header",
        lambda header: replace_report(classify_header(header), kind=kind),
    )


def test_when_the_header_and_the_analysis_disagree_the_analysis_wins(
    files: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _report_as(monkeypatch, FileKind.LORA)
    assert analyze_file(str(files["base"])).kind == "checkpoint"
    with pytest.raises(AnalysisRefused, match="Set Made for back to Automatic"):
        analyze_file(str(files["base"]), source_blocks=28)
    _report_as(monkeypatch, FileKind.CHECKPOINT)
    assert analyze_file(str(files["lora"])).kind == "lora"


def test_a_file_that_neither_analysis_takes_is_refused(
    files: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.arch import LoraNotCheckpoint

    def not_a_checkpoint(*args: object, **kwargs: object) -> object:
        raise LoraNotCheckpoint("a LoRA")

    _report_as(monkeypatch, FileKind.LORA)
    monkeypatch.setattr("anima_merger.viewmodel.analysis_run._checkpoint", not_a_checkpoint)

    with pytest.raises(AnalysisRefused, match="a.safetensors"):
        analyze_file(str(files["base"]))


def test_a_cancel_stops_the_read(files: dict[str, Path]) -> None:
    box = ProgressBox()
    box.stop()

    with pytest.raises(Cancelled):
        analyze_file(str(files["base"]), cancel=box.stopped)


def test_two_checkpoints_are_compared_with_their_map(files: dict[str, Path]) -> None:
    same = compare_files(str(files["base"]), str(files["base"]))
    pair = compare_files(str(files["base"]), str(files["other"]))
    grown = compare_files(str(files["base"]), str(files["forty"]))

    assert same.kind == "comparison" and pair.heatmap is not None
    assert pair.heatmap.blocks == 28
    assert grown.heatmap is not None and grown.heatmap.blocks == 40  # the larger is A
    assert any(note.startswith("the files were swapped") for note in grown.heatmap.notes)


# -- saving ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["base", "lora"])
def test_a_result_is_saved_as_json_and_csv_and_never_over_a_file(
    files: dict[str, Path], tmp_path: Path, which: str
) -> None:
    result = analyze_file(str(files[which]))

    written = save_json(result, str(tmp_path / f"{which}.json"))
    table = save_csv(result, str(tmp_path / f"{which}.csv"))

    assert json.loads(written.read_text(encoding="utf-8"))["schema_version"] == 1
    assert table.read_text(encoding="utf-8").count("\n") > 1
    with pytest.raises(Exception, match="exists"):
        save_json(result, str(written))


def test_a_comparison_is_saved_and_a_wrong_ending_is_refused(
    files: dict[str, Path], tmp_path: Path
) -> None:
    result = compare_files(str(files["base"]), str(files["other"]))

    assert save_json(result, str(tmp_path / "c.json")).is_file()
    assert save_csv(result, str(tmp_path / "c.csv")).is_file()
    with pytest.raises(Exception, match=r"\.csv"):
        save_csv(result, str(tmp_path / "c.txt"))


# -- the words of the map -----------------------------------------------------------------------


def test_the_map_is_in_the_language_of_the_window(files: dict[str, Path]) -> None:
    from anima_merger.heatmap.view import legend_lines, tooltip_text

    set_language("it")
    try:
        result = analyze_file(str(files["lora"]))
        heatmap = result.heatmap
        assert heatmap is not None
        legend = legend_lines(heatmap)
        tip = tooltip_text(heatmap, 0, 0)
        header = analyze_file(str(files["lora"]), header_only=True)
    finally:
        set_language("en")

    assert heatmap.title == "Quota dell'energia dell'aggiornamento per blocco"
    assert legend[0].startswith("Scala aperta: da 0")
    assert any(line.startswith("Affidabilità dei numeri: certo") for line in legend)
    assert tip.startswith("Blocco 0, tutto: ") or tip.startswith("Blocco 0, ")
    assert "Solo l'intestazione" in header.no_map
    english = analyze_file(str(files["lora"])).heatmap
    assert english is not None and english.title == "Share of the energy of the update per block"


# -- the progress box -------------------------------------------------------------------------


def test_the_progress_box_gives_a_percent_and_a_stop_flag() -> None:
    box = ProgressBox()
    assert box.percent() is None and box.counts() == (0, 0) and not box.stopped()

    box.report(50, 200)
    assert box.percent() == 25
    box.report(300, 200)
    assert box.percent() == 100
    box.report(-1, -5)
    assert box.counts() == (0, 0)
    thread = threading.Thread(target=box.stop)
    thread.start()
    thread.join()
    assert box.stopped()
