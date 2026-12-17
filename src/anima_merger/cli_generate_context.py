"""Where the settings and the data folder of `generate` are, found as the other commands do
(`setup`, `models`): the variable, the settings file, else the default (`default_data_dir`).

Nothing is created. The data folder holds the Python the image is made with, so it is checked
for who owns and who may write it before that Python is started.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from anima_merger.runtime.data_dir import (
    check_data_dir,
    chosen_data_dir,
    default_data_dir,
    settings_file,
)
from anima_merger.runtime.data_dir_access import check_data_dir_access
from anima_merger.runtime.images_dir import pictures_dir
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import Settings, load_settings

_PLATFORM = sys.platform


@dataclass(frozen=True)
class Context:
    """The settings, the places of the data folder and what to warn about it."""

    settings: Settings
    paths: RuntimePaths
    warnings: tuple[str, ...]


def load_context() -> Context:
    """SettingsError, DataDirError when they cannot be used (the message says what to do)."""
    settings = load_settings(settings_file(_PLATFORM, os.environ, Path.home()))
    default = default_data_dir(_PLATFORM, os.environ, Path.home())
    paths = RuntimePaths(
        check_data_dir(chosen_data_dir(os.environ, settings.data_dir, default)),
        _PLATFORM,
        pictures_dir(_PLATFORM, os.environ, Path.home()),
    )
    return Context(settings, paths, check_data_dir_access(paths))
