"""The runtime part of the Runtime and models window (no Qt): what `setup --check` says, in words.

The installation itself is the launcher's: it runs with the Python of the system before the
window exists, and `anima-merger setup` does the same in a terminal. The window does not install
(decision of the user, 2026-11-20): the app would install itself again into the environment it
runs from. It shows where the settings and the data are, the graphics cards and the free space,
which steps are missing and whether the GPU check passed, and says what to run (`setup_advice`).

`read_runtime` may take a second or two (`nvidia-smi`, the search for model files): the window
calls it off its thread. It creates nothing; it raises `SettingsError` or `DataDirError` when the
settings or the data folder cannot be used, with the message to show.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anima_merger
from anima_merger.bootstrap.hardware import Hardware, detect_hardware
from anima_merger.bootstrap.plan import (
    VERIFY_KEY,
    InstallPlan,
    InstallRequest,
    gpu_check_pending,
    plan_install,
    running_app_source,
)
from anima_merger.bootstrap.tools import find_git, find_python
from anima_merger.i18n import N_, t
from anima_merger.runtime.data_dir import (
    DATA_DIR_ENV,
    check_data_dir,
    chosen_data_dir,
    default_data_dir,
)
from anima_merger.runtime.data_dir_access import check_data_dir_access
from anima_merger.runtime.model_catalog import CATALOG, CatalogModel
from anima_merger.runtime.model_search import search_roots
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import load_settings
from anima_merger.viewmodel.runtime_models import ModelEntry, model_entries

SETUP_COMMAND = "anima-merger setup"
ORIGIN_DEFAULT, ORIGIN_SETTINGS, ORIGIN_VARIABLE = "default", "settings", "variable"
_GIGABYTE = 1_000_000_000
_MIB_PER_GB = 1024

STEP_TITLES = {
    "venv": N_("Create the Python environment of the app"),
    "pip": N_("Update pip in the Python environment"),
    "sd_scripts_init": N_("Prepare the sd-scripts folder"),
    "sd_scripts_fetch": N_("Download sd-scripts"),
    "sd_scripts_checkout": N_("Check out sd-scripts"),
    "requirements": N_("Install torch and the sd-scripts requirements (several GB)"),
    "app": N_("Install Anima Merger Studio in the Python environment"),
    VERIFY_KEY: N_("Check that torch sees the graphics card"),
}


@dataclass(frozen=True)
class Probes:
    """What `read_runtime` asks the system; tests give their own."""

    python: Callable[[], str | None] = find_python
    git: Callable[[], str | None] = find_git
    hardware: Callable[[Path], Hardware] = detect_hardware


@dataclass(frozen=True)
class RuntimeReport:
    settings_path: Path
    data_dir: Path
    data_dir_origin: str  # ORIGIN_DEFAULT, ORIGIN_SETTINGS or ORIGIN_VARIABLE
    hardware: Hardware
    plan: InstallPlan
    gpu_check_passed: bool
    warnings: tuple[str, ...]  # about who may write the data folder
    models: tuple[ModelEntry, ...]


def read_runtime(
    settings_path: Path,
    platform: str,
    env: Mapping[str, str],
    home: Path,
    probes: Probes | None = None,
    catalog: Sequence[CatalogModel] = CATALOG,
) -> RuntimeReport:
    """Everything the window shows, read now; nothing is created or written."""
    probes = Probes() if probes is None else probes
    settings = load_settings(settings_path)
    default = default_data_dir(platform, env, home)
    data_dir = check_data_dir(chosen_data_dir(env, settings.data_dir, default))
    if env.get(DATA_DIR_ENV):
        origin = ORIGIN_VARIABLE
    else:
        origin = ORIGIN_SETTINGS if settings.data_dir is not None else ORIGIN_DEFAULT
    paths = RuntimePaths(data_dir)
    warnings = check_data_dir_access(paths)
    request = InstallRequest(
        probes.python(), probes.git(), running_app_source(os.environ), anima_merger.__version__
    )
    return RuntimeReport(
        settings_path=settings_path,
        data_dir=data_dir,
        data_dir_origin=origin,
        hardware=probes.hardware(data_dir),
        plan=plan_install(paths, request),
        gpu_check_passed=not gpu_check_pending(paths),
        warnings=warnings,
        models=model_entries(settings, search_roots(paths, platform, env, home), catalog),
    )


def place_lines(report: RuntimeReport) -> tuple[str, str]:
    """Where the settings file and the data folder are, and what chose the folder."""
    if report.data_dir_origin == ORIGIN_VARIABLE:
        origin = t("from the variable {name}", name=DATA_DIR_ENV)
    elif report.data_dir_origin == ORIGIN_SETTINGS:
        origin = t("from the settings file")
    else:
        origin = t("the default")
    return (
        t("Settings file: {path}", path=str(report.settings_path)),
        t("Data folder: {path} ({origin})", path=str(report.data_dir), origin=origin),
    )


def _gigabytes(size: int) -> str:
    return f"{size / _GIGABYTE:.1f} GB"


def hardware_lines(report: RuntimeReport) -> tuple[str, str]:
    """The graphics cards and the free space on the disk of the data folder."""
    gpus = report.hardware.gpus
    if gpus is None:
        cards = t("not known (nvidia-smi was not found or did not answer)")
    elif not gpus:
        cards = t("none found")
    else:
        cards = "; ".join(
            f"{gpu.index}: {gpu.name}, "
            + (
                t("memory not known")
                if gpu.vram_mib is None
                else f"{gpu.vram_mib / _MIB_PER_GB:.1f} GB"
            )
            for gpu in gpus
        )
    free = report.hardware.free_bytes
    free_text = t("not known") if free is None else _gigabytes(free)
    return (
        t("Graphics card: {cards}", cards=cards),
        t("Free space: {size}", size=free_text),
    )


def _title(key: str, fallback: str) -> str:
    return t(STEP_TITLES[key]) if key in STEP_TITLES else fallback


def install_lines(report: RuntimeReport) -> tuple[str, ...]:
    """The missing steps of the installation (with what prevents them), then the GPU check."""
    steps = report.plan.install_steps
    lines: list[str] = []
    if steps:
        lines.append(t("Missing steps ({count}):", count=len(steps)))
        lines.extend(f"  - {_title(step.key, step.title)}" for step in steps)
        if report.plan.problems:
            lines.append(t("What prevents them:"))
            lines.extend(f"  - {problem}" for problem in report.plan.problems)
    else:
        lines.append(t("Nothing is missing: the runtime is complete."))
    lines.append(
        t("GPU check: passed")
        if report.gpu_check_passed
        else t("GPU check: not passed yet (the previews are not sure to work)")
    )
    return tuple(lines)


def setup_advice(report: RuntimeReport) -> str:
    """What to run when something is missing; empty when nothing is."""
    if report.plan.install_steps:
        return t(
            "The window does not install: the app runs from the environment it would change. "
            "Close the app and start it again with python3 launcher.py from the folder of the "
            "app (it installs what is missing first), or run {command} in a terminal.",
            command=SETUP_COMMAND,
        )
    if not report.gpu_check_passed:
        return t(
            "The GPU check has not passed: the previews may not work. Run {command} in a "
            "terminal to run the check again; its log says why it failed.",
            command=SETUP_COMMAND,
        )
    return ""
