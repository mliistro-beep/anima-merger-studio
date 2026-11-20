"""The Fix conflict page in the real window: modes, validation, check, start, JSON, recipe, help
and the hand-overs with the Compatibility page."""

from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from anima_merger.i18n import set_language
from anima_merger.jobs.events import JobEvent, LineEvent
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.compat_fix_page import CompatFixPage
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.widgets.help_card import HelpButton
from tests.unit.compat_cli_helpers import collide_in
from tests.unit.compat_fix_helpers import run_fix
from tests.unit.compat_helpers import factors_lora
from tests.unit.lora_resize_helpers import fixed, resize

from .compat_fix_helpers import compat_fix_page_of, fill, make_pair, settle
from .conftest import MakeWindow
from .helpers import wait_until
from .lora_resize_helpers import lora_resize_page_of
from .merge_helpers import FakeMerge


@pytest.fixture
def page(window: MainWindow) -> CompatFixPage:
    return compat_fix_page_of(window)


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return make_pair(tmp_path / "models")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "fixed.safetensors"


def compat_of(window: MainWindow) -> CompatPage:
    page = window._pages["compatibility"]
    assert isinstance(page, CompatPage)
    return page


# -- modes -------------------------------------------------------------------------------------


def advanced_widgets(page: CompatFixPage) -> list[object]:
    fields = page.fields
    return [
        fields.side_combo,
        fields.directions_edit,
        fields.blocks_edit,
        fields.reference_blocks_combo,
        fields.fix_blocks_combo,
        fields.precision_combo,
        fields.metadata_combo,
        fields.no_hash_check,
        fields.json,
    ]


def test_simple_mode_shows_the_two_loras_the_amount_and_the_output(page: CompatFixPage) -> None:
    fields = page.fields

    for shown in (fields.reference, fields.fix, fields.amount_edit, fields.output):
        assert shown.isVisible()
    assert all(not widget.isVisible() for widget in advanced_widgets(page))  # type: ignore[attr-defined]
    assert fields.amount_edit.text() == "1"
    assert not page.check_again_box.isVisible()


def test_advanced_mode_shows_everything(window: MainWindow, page: CompatFixPage) -> None:
    window.advanced_check.setChecked(True)
    QApplication.processEvents()

    assert all(widget.isVisible() for widget in advanced_widgets(page))  # type: ignore[attr-defined]
    window.advanced_check.setChecked(False)
    assert not page.fields.json.isVisible()


def test_hidden_values_are_noted_in_simple_mode_and_kept(
    window: MainWindow, page: CompatFixPage, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    fields.side_combo.select("input")
    fields.blocks_edit.setText("0-3")
    fields.json.set_path(str(tmp_path / "r.json"))

    window.advanced_check.setChecked(False)

    note = fields.hidden_note.text()
    assert fields.hidden_note.isVisible()
    assert "the input side is corrected" in note and "only the blocks 0-3" in note
    assert "the JSON report is written to 'r.json'" in note
    assert fields.current_form().side == "input"


# -- validation --------------------------------------------------------------------------------


def test_a_new_page_says_what_is_missing_and_cannot_run(page: CompatFixPage) -> None:
    settle(page)
    text = page.todo_label.text()

    assert "Choose the reference LoRA" in text and "Choose the LoRA to fix" in text
    assert "Choose where" in text
    assert not page.check_button.isEnabled() and not page.start_button.isEnabled()


def test_a_good_form_can_run(page: CompatFixPage, pair: tuple[Path, Path], out: Path) -> None:
    fill(page, *pair, out)

    assert page.todo_label.text() == ""
    assert page.check_button.isEnabled() and page.start_button.isEnabled()


def test_the_same_lora_twice_and_a_bad_amount_are_told(
    page: CompatFixPage, pair: tuple[Path, Path], out: Path
) -> None:
    fill(page, pair[0], pair[0], out)
    page.fields.amount_edit.setText("2")
    settle(page)

    text = page.todo_label.text()
    assert "the same file" in text and "The amount must be a number from 0 to 1" in text
    assert not page.start_button.isEnabled()


def test_blocks_the_loras_do_not_have_are_told(
    window: MainWindow, page: CompatFixPage, pair: tuple[Path, Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, *pair, out)
    page.fields.blocks_edit.setText("0-2,30")
    settle(page)

    assert "there is no block 30" in page.todo_label.text()


# -- check and start ----------------------------------------------------------------------------


def expected(reference: Path, fix: Path, out: Path, *tail: str) -> tuple[str, ...]:
    return (
        "compat-fix",
        f"--keep={reference}",
        f"--fix={fix}",
        f"--out={out}",
        "--amount=1.0",
        *tail,
    )


def test_check_runs_compat_fix_check_without_the_json(
    window: MainWindow,
    page: CompatFixPage,
    fake: FakeMerge,
    pair: tuple[Path, Path],
    out: Path,
    tmp_path: Path,
) -> None:
    fake.check_lines = ["Conflict fix: fix.safetensors against ref.safetensors", "Check passed."]
    window.advanced_check.setChecked(True)
    fill(page, *pair, out)
    page.fields.json.set_path(str(tmp_path / "r.json"))
    settle(page)

    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())

    assert [call.args for call in fake.calls] == [expected(*pair, out, "--check")]
    assert "No LoRA was written" in page.check_headline_label.text()
    assert "Check passed." in page.check_view.toPlainText()
    assert not out.exists() and not (tmp_path / "r.json").exists()
    assert "longer" in page.check_button.toolTip()


def test_a_check_that_finds_errors_says_so(
    page: CompatFixPage, fake: FakeMerge, pair: tuple[Path, Path], out: Path
) -> None:
    fake.exit_code = 1
    fill(page, *pair, out)

    page.check_button.click()
    wait_until(lambda: "would not start" in page.check_headline_label.text())


def test_start_sends_the_json_and_the_options_and_offers_to_check_again(
    window: MainWindow,
    page: CompatFixPage,
    fake: FakeMerge,
    pair: tuple[Path, Path],
    out: Path,
    tmp_path: Path,
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, *pair, out)
    fields = page.fields
    fields.amount_edit.setText("0.33")
    fields.side_combo.select("input")
    fields.directions_edit.setText("2")
    fields.blocks_edit.setText("0-2")
    fields.precision_combo.select("fp32")
    fields.metadata_combo.select("minimal")
    fields.no_hash_check.setChecked(True)
    fields.reference_blocks_combo.select("28")
    fields.fix_blocks_combo.select("28")
    fields.json.set_path(str(tmp_path / "r.json"))
    settle(page)

    page.start_button.click()
    wait_until(lambda: "finished" in page.result_label.text())

    (call,) = fake.calls
    assert call.args == (
        "compat-fix",
        f"--keep={pair[0]}",
        f"--fix={pair[1]}",
        f"--out={out}",
        "--amount=0.33",
        "--side=input",
        "--directions=2",
        "--blocks=0,1,2",
        "--precision=fp32",
        "--metadata=minimal",
        "--no-hash",
        "--keep-source-blocks=28",
        "--fix-source-blocks=28",
        f"--json={tmp_path / 'r.json'}",
    )
    assert "Check the pair again" in page.result_label.text()
    assert page.check_again_box.isVisible()


def test_check_again_opens_compatibility_with_the_reference_and_the_new_lora(
    window: MainWindow, page: CompatFixPage, pair: tuple[Path, Path], out: Path
) -> None:
    compat = compat_of(window)
    compat.epochs_button.setChecked(True)
    fill(page, *pair, out)
    page.start_button.click()
    wait_until(lambda: page.check_again_box.isVisible())

    page.check_again_button.click()
    QApplication.processEvents()

    assert window.stack.currentWidget() is compat
    assert compat.loras_button.isChecked()
    assert [row.path for row in compat.fields.current_form().loras] == [str(pair[0]), str(out)]
    assert page.check_again_label.text() == ""


def test_check_again_asks_before_dropping_other_loras(
    make_window: MakeWindow, pair: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    window = make_window(FakeMerge(), confirm_replace=refuse)
    window.show()
    compat = compat_of(window)
    compat.fields.lora_list.row_widgets()[0].picker.set_path(str(tmp_path / "other.safetensors"))
    page = compat_fix_page_of(window)
    fill(page, *pair, out)
    page.start_button.click()
    wait_until(lambda: page.check_again_box.isVisible())

    page.check_again_button.click()

    assert "other LoRAs: other.safetensors" in asked[0]
    assert page.check_again_label.text().startswith("Nothing was changed")
    assert window.stack.currentWidget() is page


def test_a_new_start_hides_check_again_until_it_ends(
    page: CompatFixPage, fake: FakeMerge, pair: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    fill(page, *pair, out)
    page.start_button.click()
    wait_until(lambda: page.check_again_box.isVisible())
    page.fields.output.set_path(str(tmp_path / "second.safetensors"))
    settle(page)
    fake.gate.clear()

    page.start_button.click()

    assert not page.check_again_box.isVisible()
    fake.gate.set()
    wait_until(lambda: page.check_again_box.isVisible())


def test_a_failed_fix_says_what_to_do(
    page: CompatFixPage, fake: FakeMerge, pair: tuple[Path, Path], out: Path
) -> None:
    fake.exit_code = 1
    fill(page, *pair, out)

    page.start_button.click()
    wait_until(lambda: "failed" in page.result_label.text())

    assert not page.check_again_box.isVisible()
    page.check_again()  # nothing written: nothing happens
    assert page.check_again_label.text() == ""


def test_a_lora_written_but_not_its_json_is_told_with_the_file(
    make_window: MakeWindow, pair: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    def run(
        spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
    ) -> JobResult:
        out.write_bytes(b"made")
        on_event(LineEvent(stream="out", text=f"Written: {out} (4 B)"))
        return JobResult(JobOutcome.FAILED, 1, ("the JSON was not written",))

    window = make_window(run)
    window.show()
    window.advanced_check.setChecked(True)
    page = compat_fix_page_of(window)
    fill(page, *pair, out)
    page.fields.json.set_path(str(tmp_path / "r.json"))
    settle(page)

    page.start_button.click()
    wait_until(lambda: "JSON report could not be written" in page.result_label.text())

    assert f"The LoRA was written at {out} and is complete and usable" in page.result_label.text()


def test_the_recipe_of_the_written_file_can_be_shown(
    page: CompatFixPage, fake: FakeMerge, pair: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    fake.produce = run_fix(made, *pair, amount=0.5)[1]
    fill(page, *pair, out)
    page.start_button.click()
    wait_until(lambda: page.show_recipe_button.isVisible())

    page.show_recipe_button.click()
    wait_until(lambda: page.recipe_dialog is not None)

    dialog = page.recipe_dialog
    assert isinstance(dialog, RecipeDialog)
    assert "Operation: LoRA conflict fix" in dialog.view.text()
    dialog.close()


# -- recipe load --------------------------------------------------------------------------------


def test_a_recipe_fills_the_form_and_keeps_the_output_and_the_json(
    window: MainWindow, page: CompatFixPage, pair: tuple[Path, Path], tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    fixed_file = run_fix(made, *pair, amount=0.25, blocks=frozenset({1, 2}))[1]
    window.advanced_check.setChecked(True)
    page.fields.output.set_path("/kept/out.safetensors")
    page.fields.json.set_path("/kept/r.json")
    page.fields.reference.set_path(str(pair[0]))  # its folder is looked into first

    page.load_recipe(str(fixed_file))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    form = page.fields.current_form()
    assert (form.reference, form.fix) == (str(pair[0]), str(pair[1]))
    assert (form.amount, form.blocks) == ("0.25", "1-2")
    assert (form.out, form.json) == ("/kept/out.safetensors", "/kept/r.json")


def test_the_recipe_of_another_operation_is_refused_in_plain_words(
    page: CompatFixPage, pair: tuple[Path, Path], tmp_path: Path
) -> None:
    resized = resize(tmp_path, pair[1], fixed(2))[1]

    page.load_recipe(str(resized))
    wait_until(lambda: "not a conflict fix" in page.recipe_label.text())

    assert "Open the page that made the file" in page.recipe_label.text()


def test_the_resize_page_refuses_the_recipe_of_a_fix(
    window: MainWindow, pair: tuple[Path, Path], tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    fixed_file = run_fix(made, *pair)[1]
    resize_page = lora_resize_page_of(window)

    resize_page.load_recipe(str(fixed_file))

    wait_until(lambda: "not a LoRA resize" in resize_page.recipe_label.text())


# -- the hand-over from Compatibility ------------------------------------------------------------


def colliding(folder: Path) -> tuple[Path, Path]:
    fn_a, fn_b = collide_in(range(14, 19))
    return (
        factors_lora(folder, "a.safetensors", fn_a),
        factors_lora(folder, "b.safetensors", fn_b),
    )


def checked_compat(window: MainWindow, a: Path, b: Path) -> CompatPage:
    compat = compat_of(window)
    window.show_page("compatibility")
    for row, path in zip(compat.fields.lora_list.row_widgets(), (a, b), strict=False):
        row.picker.set_path(str(path))
    wait_until(lambda: not compat.fields.is_reading())
    wait_until(lambda: not compat.is_checking_form())
    compat.run_button.click()
    wait_until(lambda: not compat.is_running())
    return compat


def fix_button(compat: CompatPage) -> object:
    buttons = [b for b in compat.suggestion_buttons if b.text() == "Fix conflict"]
    assert len(buttons) == 1
    return buttons[0]


def test_the_fix_suggestion_opens_this_page_with_the_two_loras(
    window: MainWindow, tmp_path: Path
) -> None:
    a, b = colliding(tmp_path)
    page = compat_fix_page_of(window)
    page.fields.amount_edit.setText("0.33")
    compat = checked_compat(window, a, b)
    suggestion = next(s for s in compat.result.report.suggestions if s.kind == "fix_conflict")  # type: ignore[union-attr]

    fix_button(compat).click()  # type: ignore[attr-defined]
    QApplication.processEvents()

    assert window.stack.currentWidget() is page
    form = page.fields.current_form()
    paths = (str(a), str(b))
    assert (form.reference, form.fix) == (paths[suggestion.other], paths[suggestion.lora])
    assert form.amount == "0.33"  # its other choices stay
    assert page.fields.handoff_box.isVisible()
    assert "strength 1" in page.fields.handoff_label.text()

    page.fields.reference.set_path(str(tmp_path / "x.safetensors"))
    assert not page.fields.handoff_box.isVisible()  # the line goes with the pair


def test_the_fix_hand_over_asks_before_replacing_and_waits_for_a_recipe(
    make_window: MakeWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    window = make_window(confirm_replace=refuse)
    window.show()
    page = compat_fix_page_of(window)
    page.fields.reference.set_path(str(tmp_path / "mine.safetensors"))
    a, b = colliding(tmp_path)
    compat = checked_compat(window, a, b)
    button = fix_button(compat)

    button.click()  # type: ignore[attr-defined]

    assert "other LoRAs: mine.safetensors" in asked[0]
    assert compat.send_label.text() == "Nothing was changed: the Fix conflict page keeps its LoRAs."
    assert window.stack.currentWidget() is compat
    monkeypatch.setattr(page.recipe, "is_loading", lambda: True)
    button.click()  # type: ignore[attr-defined]
    assert compat.send_label.text().startswith("The Fix conflict page is reading a recipe")
    assert len(asked) == 1


def test_a_window_without_the_pages_says_so(make_window: MakeWindow) -> None:
    from anima_merger.ui.pages import PAGES
    from anima_merger.viewmodel.compat_fix_handoff import FixPair

    window = make_window(
        specs=tuple(s for s in PAGES if s.key not in {"compat-fix", "compatibility"})
    )

    assert window.use_in_compat_fix(FixPair("a", "", "b", "")) == (
        "This window has no Fix conflict page."
    )
    assert window.check_in_compat(()) == "This window has no Compatibility page."


# -- help and language -------------------------------------------------------------------------


def test_every_option_has_a_help_button_with_a_card(
    window: MainWindow, page: CompatFixPage
) -> None:
    window.advanced_check.setChecked(True)
    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    names = (
        "keep",
        "fix",
        "amount",
        "side",
        "directions",
        "blocks",
        "keep-source-blocks",
        "fix-source-blocks",
        "precision",
        "metadata",
        "no-hash",
        "json",
        "out",
        "check",
        "limit.strength-one",
        "limit.check-again",
    )
    assert {f"compat-fix.{name}" for name in names} <= keys
    assert all(button.view().found for button in buttons)


def test_the_page_in_italian(make_window: MakeWindow, tmp_path: Path) -> None:
    set_language("it")
    window = make_window(FakeMerge())
    window.show()
    page = compat_fix_page_of(window)
    settle(page)

    assert window.current_page_title() == "Correggi conflitto"
    assert page.check_again_button.text() == "Controlla di nuovo la coppia"
    assert "Scegli la LoRA di riferimento" in page.todo_label.text()
    a, b = colliding(tmp_path)
    compat = checked_compat(window, a, b)
    assert "Correggi conflitto" in [button.text() for button in compat.suggestion_buttons]


def test_a_json_problem_alone_stops_start_but_not_check(
    window: MainWindow,
    page: CompatFixPage,
    fake: FakeMerge,
    pair: tuple[Path, Path],
    out: Path,
    tmp_path: Path,
) -> None:
    taken = tmp_path / "taken.json"
    taken.write_text("{}")
    window.advanced_check.setChecked(True)
    fill(page, *pair, out)
    page.fields.json.set_path(str(taken))
    settle(page)

    assert "only Start writes the report" in page.todo_label.text()
    assert page.check_button.isEnabled() and not page.start_button.isEnabled()
    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())
    assert fake.calls[-1].args[-1] == "--check"

    page.fields.amount_edit.setText("x")  # another problem stops Check too
    settle(page)
    assert not page.check_button.isEnabled() and not page.start_button.isEnabled()


def test_a_start_the_queue_refuses_keeps_the_pair_of_the_last_fix(
    window: MainWindow, page: CompatFixPage, pair: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    fill(page, *pair, out)
    page.start_button.click()
    wait_until(lambda: page.check_again_box.isVisible())
    other = make_pair(tmp_path / "others")
    page.fields.reference.set_path(str(other[0]))
    page.fields.output.set_path(str(tmp_path / "second.safetensors"))
    settle(page)
    window.worker.shutdown()

    page.start_button.click()
    assert "closing" in page.result_label.text()
    page.check_again_button.click()
    QApplication.processEvents()

    compat = compat_of(window)
    assert [row.path for row in compat.fields.current_form().loras] == [str(pair[0]), str(out)]
