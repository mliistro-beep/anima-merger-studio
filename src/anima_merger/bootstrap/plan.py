"""Which install steps the data folder still needs, without running anything.

Standard library only: `launcher.py` plans with the system Python, before the venv exists.

Every step can be repeated safely, so an interrupted install resumes with a new plan: the venv
is kept and sd-scripts is fetched at a pinned commit with init/fetch/checkout. The venv (after
pip), the checkout, the requirements, the app and the GPU check each leave a marker in
`<data>/markers` holding what they were done for, so a new pinned commit or a new app version
redoes exactly what is needed; a new venv always gets the requirements and the app again.

Every Python command runs in isolated mode (`-I`): the folder it is started in is not searched
for modules, so a file named like a module in the data folder or in sd-scripts cannot take its
place.

torch comes from the sd-scripts requirements; torchvision is added to the same pip run because
sd-scripts imports it but does not list it. sd-scripts leaves torch, numpy and a few others
without a version, so the same run gets `runtime-constraints.txt` (`-c`): every package of the
venv at the version the app was tested with; a change to that file reinstalls the requirements.
The app
itself is installed in the venv because the generation script uses the merge math of `core`:
without its dependencies (`--no-deps`), so that pip can never replace the torch that sd-scripts
chose; what the app needs beyond torch and numpy is in EXTRA_PACKAGES.

The GPU check is planned like a step but is not part of the installation (`install_steps`): on
a machine without a usable GPU it fails every time, and merging and analysis still work.
The runner must refuse to run a plan that has problems: the commands then hold placeholders.
"""

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.messages import message
from anima_merger.runtime.data_dir import app_home
from anima_merger.runtime.paths import RuntimePaths

SD_SCRIPTS_URL = "https://github.com/kohya-ss/sd-scripts.git"
# The commit the generation was verified with (real runs of M3.0, 2026-11-14).
SD_SCRIPTS_COMMIT = "690ea7f96c23182352ec63def76d431c6120bd2f"
# PySide6 is here because the launcher runs the GUI from the runtime venv, not the system Python.
EXTRA_PACKAGES = ("torchvision", "pydantic>=2.14", "pillow==13.0.0", "PySide6==6.12.0")
# Every package of the venv at the version the app was tested with (see the file's header).
CONSTRAINTS_FILE = Path(__file__).resolve().parent / "runtime-constraints.txt"
_CONSTRAINTS_DIGEST_CHARS = 16


CONSTRAINTS_MISSING_MESSAGE = (
    "the list of the versions to install is missing or unreadable, so the libraries cannot be "
    "installed at the versions the app was tested with"
)


def read_constraints(path: Path) -> str:
    """The text of the constraints file, or "" when it cannot be read: the plan then says so
    (a problem of the requirements step) instead of the launcher stopping at import."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _pins(constraints: str) -> str:
    """The pins alone, one per line, sorted and with the names normalized: a comment or a new
    order must not reinstall several GB."""
    pins = set()
    for line in constraints.splitlines():
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        name, _, version = text.partition("==")
        pins.add(f"{re.sub(r'[-_.]+', '-', name.strip()).lower()}=={version.strip()}")
    return "\n".join(sorted(pins))


def requirements_stamp(constraints: str) -> str:
    """What the requirements step is done for: the pinned commit, the extra packages and the
    pins of the constraints, so a change to any of them reinstalls the requirements."""
    digest = hashlib.sha256(_pins(constraints).encode()).hexdigest()[:_CONSTRAINTS_DIGEST_CHARS]
    extras = (f"+{name}" for name in EXTRA_PACKAGES)
    return " ".join((SD_SCRIPTS_COMMIT, *extras, f"constraints:{digest}"))


REQUIREMENTS_STAMP = requirements_stamp(read_constraints(CONSTRAINTS_FILE))
# The venv marker does not name the commit: a new pinned commit keeps the venv.
VENV_STAMP = "ready"

# The app needs Python 3.12 or newer; the oldest supported one is the most proven with sd-scripts.
MIN_PYTHON = (3, 12)
PYTHON_CANDIDATES = ("python3.12", "python3.13", "python3.14", "python3", "python")

NO_PYTHON_MESSAGE = (
    "No usable Python found. Install Python 3.12 or newer with venv support "
    "(on Debian/Ubuntu: sudo apt install python3-venv), then try again."
)
NO_GIT_MESSAGE = "git not found. Install git (on Debian/Ubuntu: sudo apt install git)."
APP_SOURCE_MESSAGE = "the folder of the app has no pyproject.toml, so the app cannot be installed"
APP_SOURCE_RELATIVE_MESSAGE = "the folder of the app is not a full path"
VERIFY_KEY = "verify"
REQUIREMENTS_KEY = "requirements"  # the big download: torch and its libraries

# Fails the step when torch cannot see a GPU, so a broken driver shows up at install time.
GPU_CHECK = (
    "import torch, torchvision, PIL; "
    "print('torch', torch.__version__, 'CUDA', torch.version.cuda); "
    "ok = torch.cuda.is_available(); "
    "print('GPU:', torch.cuda.get_device_name(0) if ok else 'none'); "
    "raise SystemExit(0 if ok else 'torch cannot use a GPU: the NVIDIA driver is missing or "
    "too old, or this torch was built without CUDA. Merging and analysis work without it; "
    "only the previews need the GPU.')"
)

# For every git command on the sd-scripts folder: hooks and the file system monitor of a
# repository are programs git would run, and the folder may have been prepared by someone else.
GIT_SAFE_OPTIONS = ("-c", f"core.hooksPath={os.devnull}", "-c", "core.fsmonitor=false")

# A file sd-scripts must have for the generation: without it the checkout is not complete.
_SD_SCRIPTS_PROBE = Path("library") / "anima_utils.py"
_PROJECT_FILE = "pyproject.toml"


@dataclass(frozen=True)
class InstallRequest:
    """What the plan is made for: the tools found on this system and the app to install."""

    python: str | None  # the interpreter that creates the venv; None when none was found
    git: str | None
    app_source: Path  # the folder with the app's pyproject.toml
    app_version: str
    # Install the app again at the same version: in development the code changes, the version not.
    reinstall_app: bool = False


@dataclass(frozen=True)
class InstallStep:
    key: str
    title: str
    command: tuple[str, ...]
    working_dir: Path
    # The runner writes `stamp` here after success; the step is planned again until the
    # marker holds that stamp.
    marker: Path | None = None
    stamp: str = ""
    # Removed by the runner before the command (a link loses only itself): what an earlier run
    # left there must not get into this one.
    remove_first: Path | None = None


@dataclass(frozen=True)
class InstallPlan:
    steps: tuple[InstallStep, ...]
    problems: tuple[str, ...]  # what prevents running the steps, with what to do

    @property
    def ready(self) -> bool:
        return not self.problems

    @property
    def install_steps(self) -> tuple[InstallStep, ...]:
        """The steps of the installation itself, without the GPU check."""
        return tuple(step for step in self.steps if step.key != VERIFY_KEY)


def venv_marker(paths: RuntimePaths) -> Path:
    return paths.markers_dir / "venv.stamp"


def sd_scripts_marker(paths: RuntimePaths) -> Path:
    return paths.markers_dir / "sd-scripts.stamp"


def requirements_marker(paths: RuntimePaths) -> Path:
    return paths.markers_dir / "requirements.stamp"


def app_marker(paths: RuntimePaths) -> Path:
    return paths.markers_dir / "app.stamp"


def verified_marker(paths: RuntimePaths) -> Path:
    return paths.markers_dir / "verified.stamp"


def running_app_source(env: Mapping[str, str]) -> Path:
    """The folder with the app's pyproject.toml: the one `launcher.py` gives in ANIMA_MERGER_HOME
    (the app then runs from the venv of the runtime, which is not its own folder), else the
    folder of the running code (an app started by hand from a development venv). The plan says
    so when that folder has no pyproject.toml; DataDirError when the variable is not usable."""
    home = app_home(env)
    return home if home is not None else Path(__file__).resolve().parents[3]


def install_pending(paths: RuntimePaths, app_source: Path, app_version: str) -> bool:
    """True while any install step is still missing or outdated; the GPU check does not count,
    because without a usable GPU it never passes (see `gpu_check_pending`)."""
    plan = plan_install(paths, InstallRequest(None, None, app_source, app_version))
    return bool(plan.install_steps)


def gpu_check_pending(paths: RuntimePaths) -> bool:
    """True until the GPU check passed for what is installed now: previews are not sure to work."""
    return not _is_current(verified_marker(paths), REQUIREMENTS_STAMP)


def plan_install(paths: RuntimePaths, request: InstallRequest) -> InstallPlan:
    """The steps still to run, in order, and what prevents running them."""
    venv = _venv_steps(paths, request.python)
    scripts = _sd_scripts_steps(paths, request.git)
    requirements = _requirements_steps(paths, redo=bool(venv) or bool(scripts))
    app = _app_steps(paths, request, redo=bool(venv) or bool(requirements))
    steps = venv + scripts + requirements + app
    if steps or not _is_current(verified_marker(paths), REQUIREMENTS_STAMP):
        steps = (*steps, _verify_step(paths))
    problems = (
        *((NO_PYTHON_MESSAGE,) if venv and request.python is None else ()),
        *((NO_GIT_MESSAGE,) if scripts and request.git is None else ()),
        *_constraints_problems(bool(requirements)),
        *_app_source_problems(request.app_source if app else None),
    )
    return InstallPlan(steps, problems)


def _constraints_problems(needed: bool) -> tuple[str, ...]:
    if not needed or read_constraints(CONSTRAINTS_FILE):
        return ()
    advice = "Download the app again: the file is part of it"
    return (message(CONSTRAINTS_FILE, CONSTRAINTS_MISSING_MESSAGE, advice),)


def _app_source_problems(app_source: Path | None) -> tuple[str, ...]:
    if app_source is None:
        return ()
    advice = "Start the app from its own folder, or download it again"
    if not app_source.is_absolute():
        # A relative folder could also be read by pip as an option (a folder named `-e`).
        return (message(app_source, APP_SOURCE_RELATIVE_MESSAGE, advice),)
    if (app_source / _PROJECT_FILE).is_file():
        return ()
    return (message(app_source, APP_SOURCE_MESSAGE, advice),)


def _venv_steps(paths: RuntimePaths, python: str | None) -> tuple[InstallStep, ...]:
    if paths.venv_python.exists() and _is_current(venv_marker(paths), VENV_STAMP):
        return ()
    return (
        # Also run over an existing venv: it adds pip back if ensurepip was interrupted.
        InstallStep(
            "venv",
            "Create the Python environment of the app",
            (python or "python3", "-I", "-m", "venv", str(paths.venv_dir)),
            paths.root,
        ),
        InstallStep(
            "pip",
            "Update pip in the Python environment",
            (*_pip(paths), "--upgrade", "pip"),
            paths.root,
            venv_marker(paths),
            VENV_STAMP,
        ),
    )


def _sd_scripts_steps(paths: RuntimePaths, git: str | None) -> tuple[InstallStep, ...]:
    probe = paths.sd_scripts_dir / _SD_SCRIPTS_PROBE
    if probe.exists() and _is_current(sd_scripts_marker(paths), SD_SCRIPTS_COMMIT):
        return ()
    git_path = git or "git"
    folder = str(paths.sd_scripts_dir)
    in_folder = (git_path, *GIT_SAFE_OPTIONS, "-C", folder)
    init: tuple[InstallStep, ...] = ()
    if not (paths.sd_scripts_dir / ".git").exists():
        init = (
            InstallStep(
                "sd_scripts_init",
                "Prepare the sd-scripts folder",
                # No template: hooks copied from a template folder would run at the checkout.
                (git_path, "init", "--template=", folder),
                paths.root,
            ),
        )
    return (
        *init,
        InstallStep(
            "sd_scripts_fetch",
            f"Download sd-scripts (commit {SD_SCRIPTS_COMMIT[:7]})",
            (*in_folder, "fetch", "--depth", "1", SD_SCRIPTS_URL, SD_SCRIPTS_COMMIT),
            paths.root,
        ),
        InstallStep(
            "sd_scripts_checkout",
            "Check out sd-scripts",
            # --force: the folder belongs to the app, and an interrupted checkout may have
            # left files that would otherwise block it.
            (*in_folder, "checkout", "--detach", "--force", "FETCH_HEAD"),
            paths.root,
            sd_scripts_marker(paths),
            SD_SCRIPTS_COMMIT,
        ),
    )


def _requirements_steps(paths: RuntimePaths, *, redo: bool) -> tuple[InstallStep, ...]:
    marker = requirements_marker(paths)
    if not redo and _is_current(marker, REQUIREMENTS_STAMP):
        return ()
    return (
        InstallStep(
            REQUIREMENTS_KEY,
            "Install torch and the sd-scripts requirements (several GB, can take a while)",
            (*_pip(paths), "-r", "requirements.txt", "-c", str(CONSTRAINTS_FILE), *EXTRA_PACKAGES),
            paths.sd_scripts_dir,
            marker,
            REQUIREMENTS_STAMP,
        ),
    )


def _app_steps(
    paths: RuntimePaths, request: InstallRequest, *, redo: bool
) -> tuple[InstallStep, ...]:
    marker = app_marker(paths)
    if not (redo or request.reinstall_app) and _is_current(marker, request.app_version):
        return ()
    return (
        InstallStep(
            "app",
            "Install Anima Merger Studio in the Python environment",
            # A folder is built and installed again even at the same version (--force-reinstall).
            (*_pip(paths), "--force-reinstall", "--no-deps", str(request.app_source)),
            paths.root,
            marker,
            request.app_version,
            # setuptools builds in the folder of the app and copies from `build` what an earlier
            # build left there, a module deleted since then too.
            remove_first=request.app_source / "build",
        ),
    )


def _verify_step(paths: RuntimePaths) -> InstallStep:
    return InstallStep(
        VERIFY_KEY,
        "Check that torch sees the GPU",
        (str(paths.venv_python), "-I", "-c", GPU_CHECK),
        paths.root,
        verified_marker(paths),
        REQUIREMENTS_STAMP,
    )


def _pip(paths: RuntimePaths) -> tuple[str, ...]:
    """`pip install` of the venv, for a runner without a terminal."""
    python = str(paths.venv_python)
    return (python, "-I", "-m", "pip", "install", "--disable-pip-version-check", "--no-input")


def _is_current(marker: Path, stamp: str) -> bool:
    return (_read(marker) or "").strip() == stamp


def _read(path: Path) -> str | None:
    """File text, or None when it is missing or unreadable (the step is then redone)."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
