"""The Analysis page in the real window: modes, checks, a real analysis and comparison of tiny
files, the heat map, cancel, saving, help, and the Italian window."""

import json
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from anima_merger.i18n import set_language
from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.analysis_form import AnalysisMode
from tests.synthetic import write_checkpoint, write_lora

from .conftest import MakeWindow
from .helpers import wait_until


def analysis_page_of(window: MainWindow) -> AnalysisPage:
    window.show_page("analysis")
    page = window.stack.currentWidget()
    assert isinstance(page, AnalysisPage)
    return page


def result_of(page: AnalysisPage) -> object:
    """The result shown (a function, so a type checker does not keep an earlier narrowing)."""
    return page.result


def settle(page: AnalysisPage) -> None:
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers()))
    wait_until(lambda: not page.is_checking_form())


def run(page: AnalysisPage) -> None:
    page.run_button.click()
    wait_until(lambda: not page.is_running())


@pytest.fixture
def page(window: MainWindow) -> AnalysisPage:
    return analysis_page_of(window)


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return {
        "a": write_checkpoint(folder / "a.safetensors", blocks=28, values="random", seed=1),
        "b": write_checkpoint(folder / "b.safetensors", blocks=28, values="random", seed=2),
        "lora": write_lora(folder / "l.safetensors", blocks=28, fmt="kohya"),
    }


# -- modes ------------------------------------------------------------------------------------


def test_the_first_mode_shows_the_file_and_the_second_the_two_checkpoints(
    window: MainWindow, page: AnalysisPage
) -> None:
    fields = page.fields
    assert fields.file.isVisible() and not fields.a.isVisible()
    assert not fields.header_only_check.isVisible()  # advanced
    assert page.run_button.text() == "Analyze"

    fields.compare_button.setChecked(True)

    assert fields.a.isVisible() and fields.b.isVisible() and not fields.file.isVisible()
    assert page.run_button.text() == "Compare"
    window.advanced_check.setChecked(True)
    assert not fields.header_only_check.isVisible()  # a first-mode option
    fields.file_button.setChecked(True)
    QApplication.processEvents()
    assert fields.header_only_check.isVisible() and fields.source_combo.isVisible()


def test_a_new_page_says_what_is_missing(page: AnalysisPage) -> None:
    settle(page)

    assert "Choose the checkpoint or LoRA to analyze." in page.todo_label.text()
    assert not page.run_button.isEnabled() and not page.cancel_button.isEnabled()
    assert not page.report_view.isVisible() and not page.json_button.isVisible()


def test_hidden_options_are_noted_in_simple_mode(window: MainWindow, page: AnalysisPage) -> None:
    window.advanced_check.setChecked(True)
    page.fields.header_only_check.setChecked(True)

    window.advanced_check.setChecked(False)

    assert "only the header is read" in page.fields.hidden_note.text()


# -- a real analysis ------------------------------------------------------------------------


def test_a_lora_is_analyzed_with_its_report_and_heat_map(
    page: AnalysisPage, files: dict[str, Path]
) -> None:
    page.fields.file.set_path(str(files["lora"]))
    settle(page)

    run(page)

    assert page.headline_label.text().startswith("The analysis of the LoRA is done.")
    assert page.report_view.isVisible() and "l.safetensors" in page.report_view.toPlainText()
    assert page.heatmap_view.isVisible() and page.heatmap_view.heatmap() is not None
    assert page.json_button.isVisible() and page.no_map_label.text() == ""


def test_header_only_says_why_there_is_no_map(
    window: MainWindow, page: AnalysisPage, files: dict[str, Path]
) -> None:
    window.advanced_check.setChecked(True)
    page.fields.file.set_path(str(files["a"]))
    page.fields.header_only_check.setChecked(True)
    settle(page)

    run(page)

    assert page.headline_label.text().startswith("The analysis of the checkpoint is done.")
    assert not page.heatmap_view.isVisible()
    assert page.no_map_label.text().startswith("No heat map: the weights were not read")


def test_a_generation_for_a_checkpoint_is_refused_before_running(
    window: MainWindow, page: AnalysisPage, files: dict[str, Path]
) -> None:
    window.advanced_check.setChecked(True)
    page.fields.file.set_path(str(files["a"]))
    settle(page)
    page.fields.source_combo.select("40")
    settle(page)

    assert "This file is a checkpoint" in page.todo_label.text()
    assert not page.run_button.isEnabled()


def test_two_checkpoints_are_compared(page: AnalysisPage, files: dict[str, Path]) -> None:
    page.fields.compare_button.setChecked(True)
    page.fields.a.set_path(str(files["a"]))
    page.fields.b.set_path(str(files["b"]))
    settle(page)

    run(page)

    assert page.headline_label.text().startswith("The comparison is done.")
    assert page.heatmap_view.heatmap() is not None
    assert page.map_help[AnalysisMode.COMPARE].isVisible()
    assert not page.map_help[AnalysisMode.FILE].isVisible()


def test_a_lora_in_a_comparison_is_refused(page: AnalysisPage, files: dict[str, Path]) -> None:
    page.fields.compare_button.setChecked(True)
    page.fields.a.set_path(str(files["a"]))
    page.fields.b.set_path(str(files["lora"]))
    settle(page)

    assert "Checkpoint B cannot be used yet" in page.todo_label.text()
    assert not page.run_button.isEnabled()


def test_a_failure_is_told_in_plain_words(
    page: AnalysisPage, files: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.analysis_page.analyze_file", broken)
    page.fields.file.set_path(str(files["lora"]))
    settle(page)

    run(page)

    assert page.headline_label.text().startswith("The analysis could not be done: ")
    assert "boom" not in page.headline_label.text()


# -- cancel and changes ----------------------------------------------------------------------


def test_cancel_stops_a_read_and_a_new_file_drops_the_result(
    page: AnalysisPage, files: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    stopped: list[bool] = []

    def slow(path: str, **options: object) -> object:
        cancel = options["cancel"]
        while not release.wait(0.01):
            if cancel():  # type: ignore[operator]
                stopped.append(True)
                from anima_merger.core.jobs import Cancelled

                raise Cancelled
        raise AssertionError("not cancelled")

    monkeypatch.setattr("anima_merger.ui.analysis_page.analyze_file", slow)
    page.fields.file.set_path(str(files["lora"]))
    settle(page)
    page.run_button.click()
    assert page.is_running() and page.cancel_button.isEnabled()
    assert page.progress_bar.isVisible()

    page.cancel_button.click()
    wait_until(lambda: bool(stopped))
    release.set()

    assert "cancelled" in page.headline_label.text()
    assert not page.is_running() and page.run_button.isEnabled()


def test_changing_the_file_clears_the_result(page: AnalysisPage, files: dict[str, Path]) -> None:
    page.fields.file.set_path(str(files["lora"]))
    settle(page)
    run(page)
    assert result_of(page) is not None

    page.fields.file.set_path(str(files["a"]))
    settle(page)

    assert result_of(page) is None and not page.report_view.isVisible()


# -- saving -------------------------------------------------------------------------------------


def test_the_result_is_saved_as_json_and_csv_and_a_taken_name_is_told(
    page: AnalysisPage, files: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page.fields.file.set_path(str(files["lora"]))
    settle(page)
    run(page)
    dest = tmp_path / "out.json"
    seen: dict[str, object] = {}

    def save(*args: object, **kwargs: object) -> tuple[str, str]:
        seen.update(kwargs)
        return str(dest), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)
    page.json_button.click()
    wait_until(lambda: page.saved_label.text().startswith("Saved: "))

    assert json.loads(dest.read_text(encoding="utf-8"))["kind"] == "lora"
    assert seen["options"] == QFileDialog.Option.DontConfirmOverwrite
    page.save("json", str(dest))
    wait_until(lambda: page.saved_label.text().startswith("The file could not be saved"))
    page.save("csv", str(tmp_path / "out.csv"))
    wait_until(lambda: page.saved_label.text().startswith("Saved: "))
    assert (tmp_path / "out.csv").is_file()


# -- help and language --------------------------------------------------------------------------


def test_every_option_has_a_help_button_with_a_card(window: MainWindow, page: AnalysisPage) -> None:
    window.advanced_check.setChecked(True)

    keys = {button._key for button in page.findChildren(HelpButton)}

    assert {
        "analyze.limit.modes",
        "analyze.file",
        "analyze.header-only",
        "analyze.source-blocks",
        "analyze.json",
        "analyze.csv",
        "analyze.heatmap",
        "compare.a",
        "compare.b",
        "compare.heatmap",
    } <= keys
    assert all(button.view().found for button in page.findChildren(HelpButton))


def test_the_page_in_italian(make_window: MakeWindow, files: dict[str, Path]) -> None:
    set_language("it")
    window = make_window()
    window.show()
    page = analysis_page_of(window)
    page.fields.file.set_path(str(files["lora"]))
    settle(page)

    run(page)

    assert page.run_button.text() == "Analizza" and page.json_button.text() == "Salva JSON..."
    assert page.fields.compare_button.text() == "Confronta due checkpoint"
    assert page.headline_label.text().startswith("L'analisi della LoRA è terminata.")
    heatmap = page.heatmap_view.heatmap()
    assert heatmap is not None and heatmap.title.startswith("Quota dell'energia")


def test_the_headline_says_the_labels_stay_in_italian(
    page: AnalysisPage, files: dict[str, Path]
) -> None:
    page.fields.file.set_path(str(files["lora"]))
    settle(page)

    run(page)

    assert page.headline_label.text().endswith(
        "The labels certo, probabile and da verificare su Anima stay in Italian in every language."
    )


def test_a_name_without_an_ending_is_saved_with_it(
    page: AnalysisPage, files: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page.fields.file.set_path(str(files["lora"]))
    settle(page)
    run(page)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(tmp_path / "report"), "")
    )

    page.csv_button.click()
    wait_until(lambda: page.saved_label.text().startswith("Saved: "))

    assert (tmp_path / "report.csv").is_file() and not (tmp_path / "report").exists()


def test_the_run_waits_for_the_read_of_the_file(
    page: AnalysisPage, files: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.inspect import inspect_file

    release = threading.Event()

    def slow(path: str) -> object:
        release.wait(5)
        return inspect_file(path)

    monkeypatch.setattr("anima_merger.ui.widgets.model_picker.inspect_file", slow)
    page.fields.file.set_path(str(files["lora"]))
    wait_until(lambda: not page.is_checking_form())

    page.start()

    assert not page.is_running() and not page.run_button.isEnabled()
    assert page.run_button.toolTip() == "The file is being read. Wait a moment."
    release.set()
    settle(page)
    assert page.run_button.isEnabled()


def test_the_findings_of_a_lora_are_listed_with_their_card(
    page: AnalysisPage, tmp_path: Path
) -> None:
    lora = write_lora(
        tmp_path / "alpha.safetensors",
        blocks=28,
        fmt="kohya",
        rank=2,
        metadata={"ss_network_alpha": "64"},
    )
    page.fields.file.set_path(str(lora))
    settle(page)

    run(page)

    rows = page.finding_list.rows()
    assert any(row.card_key == "checks.warning.alpha-metadata-disagrees" for row in rows)
    assert page.finding_list.isVisibleTo(page) and page.finding_list.buttons
