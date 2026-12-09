"""The Compatibility page in the real window: the form, a real check of tiny LoRAs, the maps of
each pair, a suggestion sent to the Merge LoRA page, cancel, saving, help, and the Italian
window."""

import json
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from anima_merger.i18n import set_language
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.lora_merge_page import LoraMergePage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.help_card import HelpButton
from tests.unit.compat_cli_helpers import lora_pair_same, lora_pair_unrelated
from tests.unit.compat_helpers import factors_lora, random_fn

from .conftest import MakeWindow
from .helpers import wait_until


def compat_page_of(window: MainWindow) -> CompatPage:
    window.show_page("compatibility")
    page = window.stack.currentWidget()
    assert isinstance(page, CompatPage)
    return page


def result_of(page: CompatPage) -> object:
    """The result shown (a function, so a type checker does not keep an earlier narrowing)."""
    return page.result


def settle(page: CompatPage) -> None:
    wait_until(lambda: not page.fields.is_reading())
    wait_until(lambda: not page.is_checking_form())


def run(page: CompatPage) -> None:
    page.run_button.click()
    wait_until(lambda: not page.is_running())


def choose(page: CompatPage, *paths: Path) -> None:
    rows = page.fields.lora_list.row_widgets()
    for row, path in zip(rows, paths, strict=False):
        row.picker.set_path(str(path))
    settle(page)


@pytest.fixture
def page(window: MainWindow) -> CompatPage:
    return compat_page_of(window)


# -- the form -----------------------------------------------------------------------------------


def test_a_new_page_has_two_rows_and_says_what_is_missing(page: CompatPage) -> None:
    settle(page)

    assert len(page.fields.lora_list.row_widgets()) == 2
    assert "Choose the file of LoRA 1, or remove the row." in page.todo_label.text()
    assert not page.run_button.isEnabled() and not page.cancel_button.isEnabled()
    assert not page.report_view.isVisible() and not page.saves.isVisible()


def test_one_lora_alone_is_not_enough(page: CompatPage, tmp_path: Path) -> None:
    a, _ = lora_pair_unrelated(tmp_path)
    page.fields.lora_list.row_widgets()[1].remove_requested.emit(
        page.fields.lora_list.row_widgets()[1]
    )
    choose(page, a)

    assert "Add at least 2 LoRAs" in page.todo_label.text()
    assert not page.run_button.isEnabled()


def test_a_base_of_another_generation_is_refused_before_running(
    page: CompatPage, tmp_path: Path
) -> None:
    from tests.synthetic import write_checkpoint

    a, b = lora_pair_unrelated(tmp_path)
    base = write_checkpoint(tmp_path / "forty.safetensors", blocks=40)
    choose(page, a, b)
    page.fields.base.set_path(str(base))
    settle(page)

    assert "has 40 blocks, but the LoRAs are measured on 28 blocks" in page.todo_label.text()
    assert not page.run_button.isEnabled()


# -- a real check -------------------------------------------------------------------------------


def test_two_unrelated_loras_are_green_with_report_maps_and_no_suggestion(
    page: CompatPage, tmp_path: Path
) -> None:
    choose(page, *lora_pair_unrelated(tmp_path))

    run(page)

    assert page.headline_label.text().startswith("The check is done: the overall light is green.")
    assert "Overall" in page.report_view.toPlainText()
    assert page.pair_combo.count() == 1
    assert page.shares_view.heatmap() is not None and page.overlap_view.heatmap() is not None
    assert page.shares_view.isVisible() and page.saves.isVisible()
    assert page.suggestion_buttons == []


def test_a_suggestion_opens_the_merge_lora_page_with_its_value(
    window: MainWindow, page: CompatPage, tmp_path: Path
) -> None:
    a, b = lora_pair_same(tmp_path)
    window.show_page("lora-merge")
    merge = window.stack.currentWidget()
    assert isinstance(merge, LoraMergePage)
    merge.fields.mode_combo.select("svd")
    window.show_page("compatibility")
    choose(page, a, b)
    run(page)
    assert "red" in page.headline_label.text()
    lower = next(s for s in page.result.report.suggestions if s.kind == "lower_strength")  # type: ignore[union-attr]

    page.suggestion_buttons[0].click()
    QApplication.processEvents()

    assert window.stack.currentWidget() is merge
    rows = merge.fields.lora_list.rows()
    assert [row.path for row in rows] == [str(a), str(b)]
    assert rows[lower.lora].strength == f"{lower.strength:g}"
    assert merge.fields.mode_combo.value() == "svd"  # its other choices stay


def test_changing_a_lora_drops_the_result(page: CompatPage, tmp_path: Path) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    choose(page, a, b)
    run(page)
    assert result_of(page) is not None

    page.fields.lora_list.row_widgets()[0].strength_edit.setText("0.5")
    settle(page)

    assert result_of(page) is None and not page.report_view.isVisible()


def test_cancel_stops_a_check(
    page: CompatPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    stopped: list[bool] = []

    def slow(rows: object, base: object, **options: object) -> object:
        cancel = options["cancel"]
        while not release.wait(0.01):
            if cancel():  # type: ignore[operator]
                stopped.append(True)
                from anima_merger.core.jobs import Cancelled

                raise Cancelled
        raise AssertionError("not cancelled")

    monkeypatch.setattr("anima_merger.ui.compat_page.check_loras", slow)
    choose(page, *lora_pair_unrelated(tmp_path))
    page.run_button.click()
    assert page.is_running() and page.cancel_button.isEnabled()

    page.cancel_button.click()
    wait_until(lambda: bool(stopped))
    release.set()

    assert "cancelled" in page.headline_label.text()
    assert not page.is_running() and page.run_button.isEnabled()


def test_a_failure_is_told_in_plain_words(
    page: CompatPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.compat_page.check_loras", broken)
    choose(page, *lora_pair_unrelated(tmp_path))

    run(page)

    assert page.headline_label.text() == (
        "The check could not be done: Something unexpected stopped the compatibility check. "
        "Try again; if it happens again, report it."
    )


# -- saving, help and language --------------------------------------------------------------


def test_the_result_is_saved_as_json_and_csv(
    page: CompatPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    choose(page, *lora_pair_unrelated(tmp_path))
    run(page)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "report"), "")
    )

    page.saves.json_button.click()
    wait_until(lambda: page.saves.saved_label.text().startswith("Saved: "))
    page.save("csv", str(tmp_path / "r.csv"))
    wait_until(lambda: "r.csv" in page.saves.saved_label.text())

    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["schema_version"]
    assert (tmp_path / "r.csv").is_file()


def test_every_option_has_a_help_button_with_a_card(window: MainWindow, page: CompatPage) -> None:
    window.advanced_check.setChecked(True)

    keys = {button._key for button in page.findChildren(HelpButton)}

    assert {
        "compat.lora",
        "compat.strength",
        "compat.weights",
        "compat.source-blocks",
        "compat.base",
        "compat.limit.lora-list",
        "compat.limit.uses",
        "compat.heatmap",
        "compat.json",
        "compat.csv",
    } <= keys
    assert all(button.view().found for button in page.findChildren(HelpButton))


def test_the_page_in_italian(make_window: MakeWindow, tmp_path: Path) -> None:
    set_language("it")
    window = make_window()
    window.show()
    page = compat_page_of(window)
    choose(page, *lora_pair_same(tmp_path))

    run(page)

    assert page.run_button.text() == "Controlla"
    assert page.headline_label.text().startswith(
        "Il controllo è terminato: la luce complessiva è rossa."
    )
    assert page.suggestion_buttons[0].text() == "Usa nel Merge LoRA"
    shares = page.shares_view.heatmap()
    assert shares is not None and shares.title.startswith("Energia per blocco")


def test_a_save_that_ends_after_a_new_result_says_nothing_under_it(
    page: CompatPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()

    def slow_save(result: object, dest: str) -> Path:
        release.wait(5)
        return Path(dest)

    a, b = lora_pair_unrelated(tmp_path)
    choose(page, a, b)
    run(page)
    monkeypatch.setitem(page.saves._writers, "json", slow_save)
    page.save("json", str(tmp_path / "r.json"))
    run(page)  # a new result while the save runs
    release.set()
    wait_until(lambda: not page.saves.is_saving())

    assert page.saves.saved_label.text() == ""
    assert page.saves.json_button.isEnabled()


def test_a_hand_over_asks_before_dropping_other_loras_and_waits_for_a_recipe(
    make_window: MakeWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    window = make_window(confirm_replace=refuse)
    window.show_page("lora-merge")
    merge = window.stack.currentWidget()
    assert isinstance(merge, LoraMergePage)
    other = tmp_path / "other.safetensors"
    merge.fields.lora_list.row_widgets()[0].picker.set_path(str(other))
    page = compat_page_of(window)
    a, b = lora_pair_same(tmp_path)
    choose(page, a, b)
    run(page)

    page.suggestion_buttons[0].click()

    assert "other LoRAs: other.safetensors" in asked[0]
    assert page.send_label.text() == "Nothing was changed: the Merge LoRA page keeps its LoRAs."
    assert window.stack.currentWidget() is page
    assert merge.fields.lora_list.rows()[0].path == str(other)

    monkeypatch.setattr(merge.recipe, "is_loading", lambda: True)
    page.suggestion_buttons[0].click()
    assert page.send_label.text().startswith("The Merge LoRA page is reading a recipe")
    assert len(asked) == 1


def test_the_findings_of_a_check_are_listed_with_their_card(
    page: CompatPage, tmp_path: Path
) -> None:
    tags = {"ss_tag_frequency": json.dumps({"10_x": {"mychar": 50, "1girl": 50}})}
    a = factors_lora(tmp_path, "mychar_a.safetensors", random_fn(1), metadata=tags)
    b = factors_lora(tmp_path, "mychar_b.safetensors", random_fn(2), metadata=tags)
    choose(page, a, b)

    run(page)

    keys = [row.card_key for row in page.finding_list.rows()]
    assert "checks.warning.compat-same-trigger" in keys
    assert page.finding_list.isVisibleTo(page)

    plain = tmp_path / "plain"
    plain.mkdir()
    choose(page, *lora_pair_unrelated(plain))
    run(page)
    assert page.finding_list.rows() == ()
