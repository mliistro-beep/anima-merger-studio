"""The epochs mode of the Compatibility page without Qt: what the headers say, the form checks,
the comparison of real (tiny) epochs, its map, its summary, and the saved JSON and CSV."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.cli_compat_epochs_table import epoch_labels as report_labels
from anima_merger.core.jobs import Cancelled
from anima_merger.i18n import set_language
from anima_merger.viewmodel.epochs_form import (
    EpochsForm,
    EpochsLook,
    EpochsSource,
    hidden_note,
    look_at_epochs,
    look_text,
    validate_form,
)
from anima_merger.viewmodel.epochs_run import (
    compare_epoch_files,
    order_text,
    save_csv,
    save_json,
    summary_text,
)
from anima_merger.viewmodel.progress_box import ProgressBox
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.epochs_cli_helpers import growing_training

LOOK = EpochsLook(5, "run", 28)


def fields(problems: tuple[object, ...]) -> list[str]:
    return [problem.field for problem in problems]  # type: ignore[attr-defined]


@pytest.fixture
def training(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    growing_training(folder)
    return folder


def folder_form(folder: Path, **values: object) -> EpochsForm:
    return replace(EpochsForm(folder=str(folder)), **values)  # type: ignore[arg-type]


# -- what the headers say ---------------------------------------------------------------------


def test_a_folder_of_one_training_is_looked_at(training: Path) -> None:
    look = look_at_epochs(folder_form(training))

    assert (look.count, look.training, look.target_blocks, look.problem) == (5, "run", 28, "")
    assert look_text(look) == "5 epochs of the training run, measured on 28 blocks."
    forty = look_at_epochs(folder_form(training, source_blocks="40"))
    assert forty.target_blocks == 40


def test_files_are_looked_at_and_a_generation_that_is_not_one_is_left_to_its_field(
    training: Path,
) -> None:
    files = tuple(str(path) for path in sorted(training.iterdir())[:3])
    form = EpochsForm(EpochsSource.FILES, files=files)

    assert look_at_epochs(form).count == 3
    assert look_at_epochs(replace(form, source_blocks="30")) == EpochsLook()
    assert look_text(EpochsLook(3, None, 28)) == "3 epochs, measured on 28 blocks."
    assert look_text(None) == "" and look_text(EpochsLook(problem="x")) == ""


def test_a_folder_that_is_not_one_training_says_why(tmp_path: Path, training: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    write_lora(training / "other.safetensors", blocks=28, values="random", seed=9)

    assert "no .safetensors files" in look_at_epochs(folder_form(empty)).problem
    mixed = look_at_epochs(folder_form(training)).problem
    assert mixed and "other" in mixed


# -- the form ----------------------------------------------------------------------------------


def test_the_place_of_the_epochs_is_asked_for(tmp_path: Path) -> None:
    folder = validate_form(EpochsForm(), None, None)
    one = validate_form(EpochsForm(EpochsSource.FILES, files=("a.safetensors",)), None, None)
    many = validate_form(EpochsForm(EpochsSource.FILES, files=("a",) * 31), None, None)

    assert [p.text for p in folder] == ["Choose the folder that holds the epochs of the training."]
    assert fields(one) == ["files"] and "(1 now)" in one[0].text
    assert fields(many) == ["files"] and "at most 30" in many[0].text


def test_a_look_not_read_yet_or_with_a_problem_is_told(training: Path) -> None:
    form = folder_form(training)

    (waiting,) = validate_form(form, None, None)
    (refused,) = validate_form(form, EpochsLook(problem="Two trainings"), None)

    assert waiting.text == "The epochs are being read. Wait a moment."
    assert refused.text == "The epochs cannot be compared: Two trainings"
    assert validate_form(form, LOOK, None) == ()


@pytest.mark.parametrize(
    ("values", "field", "words"),
    [
        ({"strength": "x"}, "strength", "strength"),
        ({"strength": "0"}, "strength", "nothing to compare"),
        ({"source_blocks": "30"}, "source-blocks", "30"),
        ({"weights": "blocks.30=0"}, "weights", "written for the 28 blocks"),
    ],
)
def test_the_options_given_once_are_checked(
    training: Path, values: dict[str, str], field: str, words: str
) -> None:
    problems = validate_form(folder_form(training, **values), LOOK, None)

    assert fields(problems) == [field] and words in problems[0].text


def test_block_weights_that_zero_every_block_are_refused_in_the_form(training: Path) -> None:
    look = look_at_epochs(folder_form(training))

    (zero,) = validate_form(folder_form(training, weights="global=0"), look, None)
    some = validate_form(folder_form(training, weights="global=0,blocks.3=0.5"), look, None)

    assert look.dit_keys
    assert zero.field == "weights" and "nothing to compare" in zero.text
    assert "--" not in zero.text
    assert some == ()


def test_the_base_must_be_of_the_generation_of_the_epochs(training: Path, tmp_path: Path) -> None:
    base = write_checkpoint(tmp_path / "base.safetensors", blocks=28)
    form = folder_form(training, base=str(base))

    assert validate_form(form, LOOK, 28) == ()
    (other,) = validate_form(form, LOOK, 40)
    assert other.field == "base" and "measured on 28 blocks" in other.text


def test_the_hidden_note_lists_the_weights_and_the_generation() -> None:
    note = hidden_note(EpochsForm(weights="blocks.0=0", source_blocks="40"))

    assert "block weights of every epoch (blocks.0=0)" in note
    assert "generation of the epochs: 40 blocks" in note
    assert hidden_note(EpochsForm(weights="global=1")) == ""


# -- the comparison ---------------------------------------------------------------------------


def test_a_training_is_compared_with_its_report_map_and_summary(training: Path) -> None:
    box = ProgressBox()

    result = compare_epoch_files(folder_form(training), progress=box.report, cancel=box.stopped)

    report = result.report
    assert len(report.epochs) == 5 and result.training == "run"
    assert result.labels == report_labels(report) == ("1", "2", "3", "4", "5")
    assert result.heatmap is not None and len(result.heatmap.rows) == 5
    assert result.heatmap.rows[0].part == "epoch 1" and result.no_map == ""
    assert any(line.startswith("Epochs of") or "epoch" in line for line in result.lines)
    assert report.signals and report.candidates
    summary = summary_text(result)
    assert summary.startswith(
        "The comparison of 5 epochs is done, in the order of the epoch numbers the files record."
    )
    assert "Nothing was written. The report is in English." in summary
    assert box.percent() == 100


def test_files_strength_and_base_reach_the_comparison(training: Path, tmp_path: Path) -> None:
    files = tuple(str(path) for path in sorted(training.iterdir()))
    base = write_checkpoint(tmp_path / "base.safetensors", blocks=28, values="random", seed=3)
    form = EpochsForm(EpochsSource.FILES, files=files, strength="0.5", base=str(base))

    result = compare_epoch_files(form)

    assert result.report.base_given and result.training == "run"
    assert all(row.relative_to_base is not None for row in result.report.epochs)


def test_a_cancel_stops_the_comparison(training: Path) -> None:
    box = ProgressBox()
    box.stop()

    with pytest.raises(Cancelled):
        compare_epoch_files(folder_form(training), cancel=box.stopped)


def test_weights_that_zero_every_block_are_told_as_the_command_tells_them(training: Path) -> None:
    from anima_merger.core.errors import AnimaMergerError

    with pytest.raises(AnimaMergerError, match="sets every module of the DiT"):
        compare_epoch_files(folder_form(training, weights="global=0"))


def test_the_order_of_the_epochs_is_said_in_words() -> None:
    from anima_merger.core.compat_epochs_types import EpochsReport

    def order(criterion: str) -> str:
        report = EpochsReport(28, criterion, (), (), (), (), (), (), "", "", (), (), 0, False)
        return order_text(report)

    assert order("ss_steps") == "the step counts the files record"
    assert order("file_suffix") == "the numbers at the end of the file names"
    assert order("given_order").startswith("the order you gave")
    assert order("other") == "other"


def test_a_report_with_no_block_has_no_map_and_says_why(
    training: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.compat_epochs import compare_epochs

    def no_blocks(request: object, **kwargs: object) -> object:
        return replace(compare_epochs(request, **kwargs), blocks=())  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.cli_compat_epochs.compare_epochs", no_blocks)

    result = compare_epoch_files(folder_form(training))

    assert result.heatmap is None and "no block of the transformer" in result.no_map


# -- saving and words ---------------------------------------------------------------------------


def test_the_result_is_saved_as_json_and_csv_and_never_over_a_file(
    training: Path, tmp_path: Path
) -> None:
    result = compare_epoch_files(folder_form(training))

    written = save_json(result, str(tmp_path / "e.json"))
    table = save_csv(result, str(tmp_path / "e.csv"))

    document = json.loads(written.read_text(encoding="utf-8"))
    assert document["schema_version"] == 1
    assert table.read_text(encoding="utf-8").count("\n") > 5
    with pytest.raises(Exception, match="exists"):
        save_json(result, str(written))


def test_the_map_and_the_summary_are_in_the_language_of_the_window(training: Path) -> None:
    set_language("it")
    try:
        result = compare_epoch_files(folder_form(training))
        summary = summary_text(result)
    finally:
        set_language("en")

    assert result.heatmap is not None
    assert result.heatmap.title == "Quota dell'energia per blocco, epoca per epoca"
    assert result.heatmap.rows[0].part == "epoca 1"
    assert summary.startswith("Il confronto di 5 epoche è terminato")


def test_files_in_range_and_good_weights_have_no_problem(training: Path) -> None:
    files = tuple(str(path) for path in sorted(training.iterdir()))
    form = EpochsForm(EpochsSource.FILES, files=files, weights="blocks.0-13=0.5")

    assert validate_form(form, LOOK, None) == ()


def test_epochs_without_their_own_numbers_are_labelled_by_position(tmp_path: Path) -> None:
    from anima_merger.core.compat_epochs_types import EpochsReport
    from anima_merger.heatmap.build_epochs import epoch_labels

    training = compare_epoch_files(folder_form(growing(tmp_path))).report
    unnumbered = replace(
        training, epochs=tuple(replace(row, epoch=None) for row in training.epochs)
    )

    assert isinstance(unnumbered, EpochsReport)
    assert epoch_labels(unnumbered) == ("#1", "#2", "#3", "#4", "#5")
    assert epoch_labels(unnumbered) == report_labels(unnumbered)


def growing(tmp_path: Path) -> Path:
    folder = tmp_path / "other"
    growing_training(folder)
    return folder
