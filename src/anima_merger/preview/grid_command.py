"""The command that makes the images of a grid: the grid script run by the Python of the runtime
venv, as a list of arguments (never a shell).

The cells are in the job file (`grid_job.py`); the script is given the models it shares and the
memory profiles of the heaviest cell, which it uses for the whole grid.
"""

from pathlib import Path
from types import MappingProxyType

from anima_merger.preview.command import (
    PYTHON_OPTIONS,
    Launch,
    profiles_json,
    script_environment,
)
from anima_merger.preview.request import GenerationRequest
from anima_merger.preview.vram_profile import (
    MARGIN_MIB,
    PROFILES,
    RAM_MARGIN_MIB,
    GenerationProfile,
)
from anima_merger.runtime.paths import RuntimePaths

GRID_SCRIPT_MODULE = "anima_merger.runtime_scripts.generate_grid"
SHEET_SCRIPT_MODULE = "anima_merger.runtime_scripts.make_sheet"  # no torch, no model


def grid_launch(  # noqa: PLR0913 - what the script needs: the models, the job and the memory
    paths: RuntimePaths,
    heaviest: GenerationRequest,
    *,
    job: Path,
    text_encoder: Path,
    vae: Path,
    extra_ram_mib: int = 0,
    gpu_index: int | None = None,
    profiles: tuple[GenerationProfile, ...] = PROFILES,
) -> Launch:
    """The process that makes the cells of the job file `job`; the profiles are those of
    `heaviest` (the largest image, the model with most blocks) plus `extra_ram_mib`."""
    arguments = (
        *PYTHON_OPTIONS,
        "-m", GRID_SCRIPT_MODULE,
        "--sd_scripts", str(paths.sd_scripts_dir),
        "--qwen3", str(text_encoder),
        "--vae", str(vae),
        "--profiles", profiles_json(heaviest, profiles, extra_ram_mib),
        "--margin_mib", str(MARGIN_MIB),
        "--ram_margin_mib", str(RAM_MARGIN_MIB),
        "--grid_job", str(job),
    )  # fmt: skip
    return Launch(paths.venv_python, arguments, script_environment(gpu_index), paths.root)


def sheet_launch(paths: RuntimePaths, job: Path) -> Launch:
    """The process that builds the sheets of the job file `job` and nothing else: it runs in the
    venv of the runtime (Pillow is there) but loads neither torch nor a model."""
    arguments = (*PYTHON_OPTIONS, "-m", SHEET_SCRIPT_MODULE, "--sheet_job", str(job))
    return Launch(paths.venv_python, arguments, MappingProxyType({}), paths.root)
