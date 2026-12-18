"""The layout of the app's data folder. Standard library only (see runtime/data_dir.py).

venv/        the Python environment with torch (made by the installer)
sd-scripts/  the generation code at a fixed commit (made by the installer)
models/      models the app downloaded; linked ones stay where the user keeps them
markers/     one file per finished install step
generated/   preview images, when there is no folder of pictures (`default_images_dir`)
work/        temporary files of a job (never in /tmp, which may be in RAM)
logs/        logs of the installer and of the generations
cache/       caches of pip, torch, triton and the other tools the app runs (`runtime.cache_env`)
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

from anima_merger.core.messages import message
from anima_merger.runtime.data_dir import WINDOWS, DataDirError

IMAGES_FOLDER_NAME = "Anima Merger Studio"
# For the help of the terminal, after "the folder of the images of the settings, else".
DEFAULT_IMAGES_HELP = (
    "the folder 'generated' of the data folder (inside the folder of the app when started with "
    f"launcher.py; '{IMAGES_FOLDER_NAME}' among your pictures for a development install)"
)


@dataclass(frozen=True)
class RuntimePaths:
    """Where each part of the data folder `root` is (`platform` as in `sys.platform`);
    `pictures` is the folder of pictures of the user, outside `root`, when there is one."""

    root: Path
    platform: str = field(default=sys.platform)
    pictures: Path | None = None

    def __post_init__(self) -> None:
        if not self.root.is_absolute():
            raise DataDirError(
                message(
                    self.root,
                    "the data folder is not a full path",
                    "Give the full path of the folder: install commands run inside it",
                )
            )

    @property
    def venv_dir(self) -> Path:
        return self.root / "venv"

    @property
    def venv_python(self) -> Path:
        """The interpreter of the venv, which runs the generation scripts."""
        if self.platform == WINDOWS:
            return self.venv_dir / "Scripts" / "python.exe"
        return self.venv_dir / "bin" / "python"

    @property
    def sd_scripts_dir(self) -> Path:
        return self.root / "sd-scripts"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def markers_dir(self) -> Path:
        return self.root / "markers"

    @property
    def generated_dir(self) -> Path:
        return self.root / "generated"

    @property
    def default_images_dir(self) -> Path:
        """Where the images go when the user chose no folder."""
        if self.pictures is None:
            return self.generated_dir
        return self.pictures / IMAGES_FOLDER_NAME

    @property
    def work_dir(self) -> Path:
        return self.root / "work"

    @property
    def temp_dir(self) -> Path:
        """The temporary files of an installation (`bootstrap.install_temp`): there only while
        one runs."""
        return self.root / "tmp"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def cache_dir(self) -> Path:
        """The caches of the tools the app runs (`runtime.cache_env`): they can be deleted when
        no job runs, at the price of slower first runs and downloads made again."""
        return self.root / "cache"

    @property
    def civitai_images_dir(self) -> Path:
        """The images of Civitai the Library downloaded (M5r6), one folder per SHA-256."""
        return self.root / "library" / "civitai-images"


def create_folders(paths: RuntimePaths) -> None:
    """Make the folders the app itself writes into; what is already there is kept.

    The venv and sd-scripts are left to the installer: an empty folder would look installed.
    """
    folders = (
        paths.models_dir,
        paths.markers_dir,
        paths.generated_dir,
        paths.work_dir,
        paths.logs_dir,
    )
    for folder in folders:
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DataDirError(
                message(
                    folder,
                    f"the folder could not be created ({type(exc).__name__})",
                    "Check that the data folder is writable and that no file has this name, "
                    "or choose another data folder",
                )
            ) from exc
