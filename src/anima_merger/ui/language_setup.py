"""The language of the window, chosen once when the app starts and then fixed.

The labels come from `anima_merger.i18n`; the standard texts of Qt itself (the buttons of a
question, the file dialogs) come from its own `qtbase_<language>.qm` files. A language whose
texts cannot be loaded never stops the app: the problem is logged and the window starts in
English for what could not be loaded.
"""

import logging
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QTranslator
from PySide6.QtWidgets import QApplication

from anima_merger.i18n import SOURCE_LANGUAGE, current_language, set_language
from anima_merger.i18n.errors import I18nError
from anima_merger.runtime.language import Language, language_of_settings_file

_log = logging.getLogger(__name__)


def install_qt_translator(
    app: QApplication, language: str, translations_path: str | None = None
) -> QTranslator | None:
    """Install the translation of Qt's standard texts for `language`; the translator, or None
    when the language is English or the file cannot be loaded (that is logged)."""
    if language == SOURCE_LANGUAGE:
        return None
    folder = translations_path or QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    name = f"qtbase_{language}"
    translator = QTranslator(app)
    if not translator.load(name, folder):
        _log.warning(
            "The Qt translation %s was not found in %s: the standard buttons and dialogs of "
            "Qt stay in English",
            name,
            Path(folder),
        )
        return None
    app.installTranslator(translator)
    return translator


def setup_language(app: QApplication, settings_path: Path, locale_name: str) -> Language:
    """Read the language from the settings file (else the system's), set it for every text and
    install Qt's own translation; the language the window will use. Call it before the window
    is built."""
    language = language_of_settings_file(settings_path, locale_name)
    try:
        set_language(language)
    except I18nError:
        _log.exception("The interface texts for %r cannot be loaded: starting in English", language)
        return current_language()
    install_qt_translator(app, language)
    return language
