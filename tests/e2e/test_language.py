"""The window follows the language: Italian or English from the start, never changing while it
runs, with the notice in Settings when the saved language will apply at the next start."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QTranslator
from PySide6.QtWidgets import QApplication, QLabel, QTableWidget, QWidget
from pytestqt.qtbot import QtBot

from anima_merger.i18n import current_language, set_language
from anima_merger.i18n.errors import MalformedCatalogue
from anima_merger.runtime.language import language_of_settings_file
from anima_merger.ui.history_page import HistoryPage
from anima_merger.ui.language_setup import install_qt_translator, setup_language
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.pages import PageContext, PageSpec
from anima_merger.ui.placeholder_page import PlaceholderPage

from .conftest import MakeWindow
from .test_main_window import select, titles

ITALIAN_TITLES = [
    "Merge",
    "Bake LoRA",
    "Merge LoRA",
    "Resize LoRA",
    "Estrai LoRA",
    "Analisi",
    "Compatibilità",
    "Correggi conflitto",
    "Anteprima",
    "Converti e rimappa",
    "Libreria LoRA",
    "Storico",
    "Coda",
    "Impostazioni",
]


@pytest.fixture(autouse=True)
def remove_installed_translators(qtbot: QtBot) -> Iterator[None]:
    """`setup_language` installs Qt's own Italian translation on the shared application: take
    every translator a test installed off again, so later tests see English standard texts."""
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    before = set(app.findChildren(QTranslator))
    yield
    for translator in app.findChildren(QTranslator):
        if translator not in before:
            app.removeTranslator(translator)


def header_text(table: QTableWidget, column: int) -> str:
    item = table.horizontalHeaderItem(column)
    assert item is not None
    return item.text()


def cell_text(table: QTableWidget, row: int, column: int) -> str:
    item = table.item(row, column)
    assert item is not None
    return item.text()


def labels_of(window: MainWindow) -> list[str]:
    return [label.text() for label in window.findChildren(QLabel)]


def test_the_window_in_italian_shows_the_sidebar_in_italian(make_window: MakeWindow) -> None:
    set_language("it")

    window = make_window()

    assert titles(window) == ITALIAN_TITLES
    assert window.sidebar.accessibleName() == "Pagine"


def test_the_window_in_english_shows_the_sidebar_in_english(make_window: MakeWindow) -> None:
    window = make_window()

    assert titles(window)[0] == "Merge"
    assert titles(window)[-2:] == ["Queue", "Settings"]
    assert window.sidebar.accessibleName() == "Pages"


def test_a_page_not_built_yet_is_in_italian(qtbot: QtBot) -> None:
    set_language("it")
    page = PlaceholderPage("Storico", "Le operazioni fatte.")
    qtbot.addWidget(page)

    texts = [label.text() for label in page.findChildren(QLabel)]
    assert "Disponibile in una versione successiva." in texts
    assert "Coming in a later version." not in texts


def test_the_history_page_in_italian(make_window: MakeWindow, qtbot: QtBot) -> None:
    set_language("it")
    window = make_window()
    window.show()

    select(window, "Storico")
    page = window.stack.currentWidget()
    assert isinstance(page, HistoryPage)
    qtbot.waitUntil(lambda: not page.is_busy(), timeout=10_000)

    assert page.refresh_button.text() == "Aggiorna"
    assert page.remove_button.text() == "Togli dallo Storico"
    assert "Lo Storico è vuoto" in page.message_label.text()


def test_the_queue_in_italian(make_window: MakeWindow) -> None:
    set_language("it")
    window = make_window()
    page = window.queue_page

    assert page.cancel_button.text() == "Annulla"
    assert page.remove_button.text() == "Rimuovi i lavori conclusi"
    assert page.copy_button.text() == "Copia il comando"
    assert header_text(page.table, 2) == "Stato"
    assert "Ancora nessun lavoro" in page.empty_label.text()
    assert page.log_view.copy_button.text() == "Copia"
    assert "Seleziona un lavoro" in page.cancel_button.toolTip()


def test_the_queue_in_english(make_window: MakeWindow) -> None:
    page = make_window().queue_page

    assert page.cancel_button.text() == "Cancel"
    assert header_text(page.table, 2) == "Status"


def test_the_settings_in_italian(make_window: MakeWindow) -> None:
    set_language("it")
    page = make_window(locale_name="it_IT").settings_page

    assert page.save_button.text() == "Salva"
    assert page.reload_button.text() == "Ricarica"
    assert page.gpu_spin.specialValueText() == "Automatica"
    assert page.language_combo.itemText(0) == "Automatica (ora: Italiano)"
    assert page.data_dir_picker.browse_button.text() == "Sfoglia..."
    assert header_text(page.models_table, 1) == "Stato"
    assert cell_text(page.models_table, 0, 1) == "Non collegato"
    assert "In uso ora" in page.data_dir_note.text()


def test_the_settings_in_english(make_window: MakeWindow) -> None:
    page = make_window().settings_page

    assert page.save_button.text() == "Save"
    assert page.language_combo.itemText(0).startswith("Automatic (now:")
    assert "In use now" in page.data_dir_note.text()


def test_saving_in_italian_says_so_in_italian(make_window: MakeWindow) -> None:
    set_language("it")
    page = make_window().settings_page

    page.save_button.click()

    assert page.message_label.text().startswith("Salvato.")


def test_saving_a_different_language_shows_the_notice_and_keeps_the_window(
    make_window: MakeWindow, settings_path: Path
) -> None:
    window = make_window()
    page = window.settings_page
    before = titles(window)
    page.language_combo.setCurrentIndex(page.language_combo.findData("it"))

    page.save_button.click()

    assert json.loads(settings_path.read_text(encoding="utf-8"))["explanation_language"] == "it"
    assert "next time the app starts" in page.message_label.text()
    assert current_language() == "en"
    assert titles(window) == before
    assert page.save_button.text() == "Save"


def test_the_notice_is_in_the_language_of_the_window(
    make_window: MakeWindow, settings_path: Path
) -> None:
    set_language("it")
    page = make_window().settings_page
    page.language_combo.setCurrentIndex(page.language_combo.findData("en"))

    page.save_button.click()

    assert "prossimo avvio" in page.message_label.text()
    assert current_language() == "it"


def test_saving_the_language_already_running_shows_no_notice(make_window: MakeWindow) -> None:
    page = make_window().settings_page
    page.language_combo.setCurrentIndex(page.language_combo.findData("en"))

    page.save_button.click()

    assert page.message_label.text() == "Saved."


def test_automatic_that_means_the_running_language_shows_no_notice(
    make_window: MakeWindow,
) -> None:
    page = make_window(locale_name="de_DE").settings_page

    page.save_button.click()

    assert page.message_label.text() == "Saved."


def test_the_guide_cards_follow_the_language_of_the_window_not_the_file(
    make_window: MakeWindow, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps({"version": 1, "explanation_language": "it"}), encoding="utf-8"
    )
    seen: list[PageContext] = []

    def build(context: PageContext) -> QWidget:
        seen.append(context)
        return QWidget()

    make_window(specs=(PageSpec("x", "X", "One.", build),))  # the window started in English

    assert seen[0].language() == "en"
    set_language("it")
    assert seen[0].language() == "it"


# -- the start of the app --------------------------------------------------------------------


def test_the_start_reads_the_language_of_the_settings(qtbot: QtBot, settings_path: Path) -> None:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps({"version": 1, "explanation_language": "it"}), encoding="utf-8"
    )
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    language = setup_language(app, settings_path, "en_US")

    assert language == "it"
    assert current_language() == "it"
    assert language_of_settings_file(settings_path, "en_US") == "it"


def test_the_start_follows_the_system_when_the_choice_is_automatic(
    qtbot: QtBot, settings_path: Path
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    assert setup_language(app, settings_path, "it_IT") == "it"
    assert current_language() == "it"


def test_standard_qt_texts_follow_the_language(qtbot: QtBot) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    translator = install_qt_translator(app, "it")

    assert translator is not None
    try:
        assert QCoreApplication.translate("QPlatformTheme", "Cancel") == "Annulla"
    finally:
        app.removeTranslator(translator)


def test_english_needs_no_qt_translator(qtbot: QtBot) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    assert install_qt_translator(app, "en") is None


def test_a_missing_qt_translation_file_is_logged_and_the_app_goes_on(
    qtbot: QtBot, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    with caplog.at_level(logging.WARNING):
        translator = install_qt_translator(app, "it", translations_path=str(tmp_path))

    assert translator is None
    assert "qtbase_it" in caplog.text


def test_texts_that_cannot_be_loaded_never_stop_the_start(
    qtbot: QtBot,
    settings_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def refuse(language: str) -> None:
        raise MalformedCatalogue("the text file it/x.toml is damaged. Reinstall the app")

    monkeypatch.setattr("anima_merger.ui.language_setup.set_language", refuse)
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    with caplog.at_level(logging.ERROR):
        language = setup_language(app, settings_path, "it_IT")

    assert language == "en"
    assert current_language() == "en"
    assert "starting in English" in caplog.text
