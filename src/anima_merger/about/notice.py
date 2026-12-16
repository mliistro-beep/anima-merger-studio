"""The texts of Information and the acceptance of the notice "Before you start".

The texts are data files inside the package (`about/texts`): the notice in each language, and
copies of `LICENSE` and `THIRD_PARTY_NOTICES.md` (a test keeps them equal to the files of the
repository), so the app installed can show them. The acceptance is the version of the notice
saved in the settings: a new version of the text (`NOTICE_VERSION`) asks again. It is not an
acceptance of the GPL, which needs none to use the program.
"""

from importlib import resources
from pathlib import Path
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.language import Language
from anima_merger.runtime.settings import Settings, load_settings, save_settings

APP_NAME: Final = "Anima Merger Studio"
AUTHOR: Final = "Mauro Liistro"
LICENSE_NAME: Final = "GPL-3.0-or-later"
# Raise it when the meaning of the notice changes: every user is asked to accept again
NOTICE_VERSION: Final = 1


def _text(name: str) -> str:
    return resources.files("anima_merger.about").joinpath("texts", name).read_text("utf-8")


def notice_text(language: Language) -> str:
    """The notice "Before you start" (Markdown) in `language`."""
    return _text(f"notice.{language}.md")


def license_text() -> str:
    """The full text of the GNU General Public License, version 3."""
    return _text("LICENSE.txt")


def credits_text() -> str:
    """The credits: the work of others the app follows, reuses or runs (Markdown)."""
    return _text("THIRD_PARTY_NOTICES.md")


def notice_accepted(settings_path: Path) -> bool:
    """Whether the user accepted the notice as it is now; a settings file that cannot be read
    has not (the window asks again, and saving then says what is wrong)."""
    try:
        settings = load_settings(settings_path)
    except (AnimaMergerError, OSError):
        return False
    return settings.accepted_notice == NOTICE_VERSION


def accept_notice(settings_path: Path) -> Settings:
    """Save that the user accepted the notice as it is now, keeping the other settings.
    `SettingsError` or `OSError` when the settings file cannot be read or written."""
    settings = load_settings(settings_path).model_copy(update={"accepted_notice": NOTICE_VERSION})
    save_settings(settings_path, settings)
    return settings
