"""The pure install planner: which steps the data folder still needs, without running anything."""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from anima_merger.bootstrap.plan import (
    APP_SOURCE_MESSAGE,
    APP_SOURCE_RELATIVE_MESSAGE,
    CONSTRAINTS_FILE,
    EXTRA_PACKAGES,
    GIT_SAFE_OPTIONS,
    GPU_CHECK,
    MIN_PYTHON,
    NO_GIT_MESSAGE,
    NO_PYTHON_MESSAGE,
    PYTHON_CANDIDATES,
    REQUIREMENTS_STAMP,
    SD_SCRIPTS_COMMIT,
    SD_SCRIPTS_URL,
    VENV_STAMP,
    InstallPlan,
    InstallRequest,
    InstallStep,
    gpu_check_pending,
    install_pending,
    plan_install,
)
from anima_merger.runtime.paths import RuntimePaths

ALL_KEYS = (
    "venv",
    "pip",
    "sd_scripts_init",
    "sd_scripts_fetch",
    "sd_scripts_checkout",
    "requirements",
    "app",
    "verify",
)
VERSION = "0.1.0"
SRC = str(Path(__file__).parents[2] / "src")


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths(tmp_path / "data", platform="linux")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    folder = tmp_path / "app"
    folder.mkdir()
    (folder / "pyproject.toml").write_text("[project]\n")
    return folder


def request_for(source: Path, **changes: object) -> InstallRequest:
    values = {
        "python": "/usr/bin/python3.12",
        "git": "/usr/bin/git",
        "app_source": source,
        "app_version": VERSION,
    }
    return InstallRequest(**{**values, **changes})  # type: ignore[arg-type]


def pip_install(paths: RuntimePaths) -> tuple[str, ...]:
    python = str(paths.venv_python)
    return (python, "-I", "-m", "pip", "install", "--disable-pip-version-check", "--no-input")


def keys(plan: InstallPlan) -> tuple[str, ...]:
    return tuple(step.key for step in plan.steps)


def step(plan: InstallPlan, key: str) -> InstallStep:
    return next(s for s in plan.steps if s.key == key)


def run_steps(plan: InstallPlan, paths: RuntimePaths, until: str | None = None) -> None:
    """Pretend the steps ran: make what each leaves behind and write its marker."""
    for done in plan.steps:
        if done.key == until:
            return
        if done.key == "venv":
            paths.venv_python.parent.mkdir(parents=True, exist_ok=True)
            paths.venv_python.write_text("")
        if done.key == "sd_scripts_init":
            (paths.sd_scripts_dir / ".git").mkdir(parents=True, exist_ok=True)
        if done.key == "sd_scripts_checkout":
            (paths.sd_scripts_dir / "library").mkdir(parents=True, exist_ok=True)
            (paths.sd_scripts_dir / "library" / "anima_utils.py").write_text("")
        if done.marker is not None:
            done.marker.parent.mkdir(parents=True, exist_ok=True)
            done.marker.write_text(done.stamp + "\n")


def installed(paths: RuntimePaths, source: Path) -> None:
    run_steps(plan_install(paths, request_for(source)), paths)


def test_an_empty_data_folder_needs_every_step_in_order(paths: RuntimePaths, source: Path) -> None:
    plan = plan_install(paths, request_for(source))
    assert keys(plan) == ALL_KEYS
    assert plan.problems == ()
    assert plan.ready


def test_planning_writes_nothing(paths: RuntimePaths, source: Path) -> None:
    plan_install(paths, request_for(source))
    assert not paths.root.exists()


def test_a_complete_install_needs_nothing(paths: RuntimePaths, source: Path) -> None:
    installed(paths, source)
    plan = plan_install(paths, request_for(source))
    assert plan.steps == ()
    assert plan.ready
    assert not install_pending(paths, source, VERSION)


def test_an_empty_folder_is_pending(paths: RuntimePaths, source: Path) -> None:
    assert install_pending(paths, source, VERSION)


@pytest.mark.parametrize(
    ("stopped_at", "expected"),
    [
        # The venv step runs again over the venv: it puts pip back if ensurepip was interrupted.
        ("pip", ALL_KEYS),
        ("sd_scripts_init", ALL_KEYS[2:]),
        ("sd_scripts_fetch", ALL_KEYS[3:]),
        ("sd_scripts_checkout", ALL_KEYS[3:]),  # a fetch cannot be told from none: fetch again
        ("requirements", ALL_KEYS[5:]),
        ("app", ALL_KEYS[6:]),
        ("verify", ALL_KEYS[7:]),
    ],
)
def test_an_interrupted_install_resumes_where_it_stopped(
    paths: RuntimePaths, source: Path, stopped_at: str, expected: tuple[str, ...]
) -> None:
    run_steps(plan_install(paths, request_for(source)), paths, until=stopped_at)

    plan = plan_install(paths, request_for(source))

    assert keys(plan) == expected


def test_the_venv_step_runs_the_chosen_python(paths: RuntimePaths, source: Path) -> None:
    plan = plan_install(paths, request_for(source, python="/opt/py/bin/python3.13"))
    venv = step(plan, "venv")
    assert venv.command == ("/opt/py/bin/python3.13", "-I", "-m", "venv", str(paths.venv_dir))
    assert venv.marker is None
    pip = step(plan, "pip")
    assert pip.command == (*pip_install(paths), "--upgrade", "pip")
    assert pip.marker == paths.markers_dir / "venv.stamp"
    assert pip.stamp == VENV_STAMP


def test_sd_scripts_is_fetched_at_the_pinned_commit(paths: RuntimePaths, source: Path) -> None:
    plan = plan_install(paths, request_for(source, git="/usr/local/bin/git"))
    folder = str(paths.sd_scripts_dir)
    init = step(plan, "sd_scripts_init").command
    assert init == ("/usr/local/bin/git", "init", "--template=", folder)
    fetch = step(plan, "sd_scripts_fetch").command
    assert fetch == (
        "/usr/local/bin/git",
        *GIT_SAFE_OPTIONS,
        "-C",
        folder,
        "fetch",
        "--depth",
        "1",
        SD_SCRIPTS_URL,
        SD_SCRIPTS_COMMIT,
    )
    checkout = step(plan, "sd_scripts_checkout")
    assert checkout.command[-4:] == ("checkout", "--detach", "--force", "FETCH_HEAD")
    assert checkout.command[1:5] == GIT_SAFE_OPTIONS
    assert GIT_SAFE_OPTIONS == ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false")
    assert checkout.marker == paths.markers_dir / "sd-scripts.stamp"
    assert checkout.stamp == SD_SCRIPTS_COMMIT
    assert SD_SCRIPTS_URL == "https://github.com/kohya-ss/sd-scripts.git"
    assert len(SD_SCRIPTS_COMMIT) == 40


def test_the_requirements_come_from_sd_scripts_with_the_extra_packages(
    paths: RuntimePaths, source: Path
) -> None:
    requirements = step(plan_install(paths, request_for(source)), "requirements")
    assert requirements.command == (
        *pip_install(paths),
        "-r",
        "requirements.txt",
        "-c",
        str(CONSTRAINTS_FILE),
        *EXTRA_PACKAGES,
    )
    assert requirements.working_dir == paths.sd_scripts_dir
    assert requirements.stamp == REQUIREMENTS_STAMP
    assert "torchvision" in EXTRA_PACKAGES
    assert "pillow==13.0.0" in EXTRA_PACKAGES  # draws the sheets of a grid
    assert SD_SCRIPTS_COMMIT in REQUIREMENTS_STAMP
    assert all(name in REQUIREMENTS_STAMP for name in EXTRA_PACKAGES)


def test_the_app_is_installed_in_the_venv_from_its_source(
    paths: RuntimePaths, source: Path
) -> None:
    app = step(plan_install(paths, request_for(source)), "app")
    assert app.command == (*pip_install(paths), "--force-reinstall", "--no-deps", str(source))
    assert app.marker == paths.markers_dir / "app.stamp"
    assert app.stamp == VERSION
    # setuptools builds in the folder of the app: what an earlier build left there (a module
    # since deleted) would end up in the installed app.
    assert app.remove_first == source / "build"


def test_only_the_app_step_removes_a_folder_first(paths: RuntimePaths, source: Path) -> None:
    plan = plan_install(paths, request_for(source))
    assert [s.key for s in plan.steps if s.remove_first is not None] == ["app"]


def test_a_new_app_version_redoes_only_the_app_and_the_check(
    paths: RuntimePaths, source: Path
) -> None:
    installed(paths, source)
    plan = plan_install(paths, request_for(source, app_version="0.2.0"))
    assert keys(plan) == ("app", "verify")
    assert install_pending(paths, source, "0.2.0")


def test_the_app_step_can_be_asked_for_at_the_same_version(
    paths: RuntimePaths, source: Path
) -> None:
    # In development the version does not change when the code does.
    installed(paths, source)
    plan = plan_install(paths, request_for(source, reinstall_app=True))
    assert keys(plan) == ("app", "verify")
    assert not install_pending(paths, source, VERSION)


def test_a_new_pinned_commit_keeps_the_venv(paths: RuntimePaths, source: Path) -> None:
    installed(paths, source)
    (paths.markers_dir / "sd-scripts.stamp").write_text("0" * 40)

    plan = plan_install(paths, request_for(source))

    # The .git folder is there, so no init; the requirements follow the new checkout.
    assert keys(plan) == (
        "sd_scripts_fetch",
        "sd_scripts_checkout",
        "requirements",
        "app",
        "verify",
    )


def test_a_new_venv_always_gets_the_requirements_and_the_app_again(
    paths: RuntimePaths, source: Path
) -> None:
    installed(paths, source)
    paths.venv_python.unlink()

    plan = plan_install(paths, request_for(source))

    assert keys(plan) == ("venv", "pip", "requirements", "app", "verify")


def test_missing_sd_scripts_files_are_fetched_again(paths: RuntimePaths, source: Path) -> None:
    installed(paths, source)
    (paths.sd_scripts_dir / "library" / "anima_utils.py").unlink()
    plan = plan_install(paths, request_for(source))
    assert keys(plan)[:2] == ("sd_scripts_fetch", "sd_scripts_checkout")


REDONE = {
    "venv": ("venv", "pip", "requirements", "app", "verify"),
    "sd-scripts": ("sd_scripts_fetch", "sd_scripts_checkout", "requirements", "app", "verify"),
    "requirements": ("requirements", "app", "verify"),
    "app": ("app", "verify"),
    "verified": ("verify",),
}


@pytest.mark.parametrize("name", sorted(REDONE))
def test_a_marker_that_cannot_be_read_redoes_its_step_and_what_follows(
    paths: RuntimePaths, source: Path, name: str
) -> None:
    installed(paths, source)
    marker = paths.markers_dir / f"{name}.stamp"
    marker.unlink()
    marker.mkdir()  # a folder in its place: unreadable as text

    assert keys(plan_install(paths, request_for(source))) == REDONE[name]


@pytest.mark.parametrize("name", sorted(REDONE))
def test_a_missing_marker_redoes_its_step_and_what_follows(
    paths: RuntimePaths, source: Path, name: str
) -> None:
    installed(paths, source)
    (paths.markers_dir / f"{name}.stamp").unlink()
    assert keys(plan_install(paths, request_for(source))) == REDONE[name]


def test_without_the_markers_folder_everything_is_redone_but_the_init(
    paths: RuntimePaths, source: Path
) -> None:
    installed(paths, source)
    for marker in paths.markers_dir.iterdir():
        marker.unlink()
    paths.markers_dir.rmdir()
    expected = tuple(key for key in ALL_KEYS if key != "sd_scripts_init")
    assert keys(plan_install(paths, request_for(source))) == expected


def test_sd_scripts_files_without_git_data_start_from_the_init(
    paths: RuntimePaths, source: Path
) -> None:
    installed(paths, source)
    (paths.sd_scripts_dir / ".git").rmdir()
    (paths.markers_dir / "sd-scripts.stamp").write_text("0" * 40)
    plan = plan_install(paths, request_for(source))
    assert keys(plan)[:3] == ("sd_scripts_init", "sd_scripts_fetch", "sd_scripts_checkout")


def test_the_gpu_check_is_not_part_of_the_installation(paths: RuntimePaths, source: Path) -> None:
    # Without a usable GPU the check never passes: the install must still count as done.
    run_steps(plan_install(paths, request_for(source)), paths, until="verify")

    plan = plan_install(paths, request_for(source))

    assert keys(plan) == ("verify",)
    assert plan.install_steps == ()
    assert not install_pending(paths, source, VERSION)
    assert gpu_check_pending(paths)


def test_after_the_gpu_check_nothing_is_pending(paths: RuntimePaths, source: Path) -> None:
    installed(paths, source)
    assert not gpu_check_pending(paths)


def test_the_app_dependencies_are_installed_with_the_requirements() -> None:
    # The app goes in with --no-deps, so what it needs must be in the requirements step:
    # torch and numpy come from sd-scripts, the rest from EXTRA_PACKAGES, at the same versions.
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    needed = [d for d in project["project"]["dependencies"] if not d.startswith(("torch", "numpy"))]
    assert needed
    assert all(dependency in EXTRA_PACKAGES for dependency in needed)


def test_a_relative_source_folder_is_a_problem(paths: RuntimePaths) -> None:
    plan = plan_install(paths, request_for(Path("-e")))
    assert len(plan.problems) == 1
    assert APP_SOURCE_RELATIVE_MESSAGE in plan.problems[0]


def test_the_source_folder_does_not_matter_when_the_app_is_installed(
    paths: RuntimePaths, source: Path, tmp_path: Path
) -> None:
    installed(paths, source)
    (paths.markers_dir / "verified.stamp").unlink()
    plan = plan_install(paths, request_for(tmp_path / "gone"))
    assert keys(plan) == ("verify",)
    assert plan.problems == ()


@pytest.mark.parametrize(("has_gpu", "code"), [(True, 0), (False, 1)])
def test_the_gpu_check_runs_and_reports(tmp_path: Path, has_gpu: bool, code: int) -> None:
    stubs = tmp_path / "stubs"
    (stubs / "torch").mkdir(parents=True)
    (stubs / "torch" / "__init__.py").write_text(
        "__version__ = '9.9'\n"
        "class version: cuda = '12.8'\n"
        "class cuda:\n"
        f"    is_available = staticmethod(lambda: {has_gpu})\n"
        "    get_device_name = staticmethod(lambda index: 'Test GPU')\n"
    )
    (stubs / "torchvision.py").write_text("")
    (stubs / "PIL.py").write_text("")

    done = subprocess.run(
        [sys.executable, "-c", GPU_CHECK],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(stubs)},
    )

    assert done.returncode == code
    assert "torch 9.9 CUDA 12.8" in done.stdout
    if has_gpu:
        assert "GPU: Test GPU" in done.stdout
    else:
        assert "only the previews need the GPU" in done.stderr


def test_the_check_fails_when_pillow_is_missing(tmp_path: Path) -> None:
    stubs = tmp_path / "stubs"
    (stubs / "torch").mkdir(parents=True)
    (stubs / "torch" / "__init__.py").write_text("__version__ = '9.9'\n")
    (stubs / "torchvision.py").write_text("")

    done = subprocess.run(
        [sys.executable, "-c", GPU_CHECK],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(stubs)},
    )

    assert done.returncode != 0 and "PIL" in done.stderr


def test_an_install_made_before_pillow_was_added_redoes_the_requirements_only(
    paths: RuntimePaths, source: Path
) -> None:
    installed(paths, source)
    before = REQUIREMENTS_STAMP.replace(" +pillow==13.0.0", "")
    assert before != REQUIREMENTS_STAMP
    (paths.markers_dir / "requirements.stamp").write_text(before)

    assert keys(plan_install(paths, request_for(source))) == REDONE["requirements"]


def test_a_marker_with_other_bytes_is_not_current(paths: RuntimePaths, source: Path) -> None:
    installed(paths, source)
    (paths.markers_dir / "verified.stamp").write_bytes(b"\xff\xfe garbage")
    assert keys(plan_install(paths, request_for(source))) == ("verify",)


def test_a_failed_gpu_check_is_planned_again_alone(paths: RuntimePaths, source: Path) -> None:
    run_steps(plan_install(paths, request_for(source)), paths, until="verify")
    plan = plan_install(paths, request_for(source))
    assert keys(plan) == ("verify",)
    verify = plan.steps[0]
    assert verify.command == (str(paths.venv_python), "-I", "-c", GPU_CHECK)
    assert verify.marker == paths.markers_dir / "verified.stamp"


def test_the_gpu_check_says_what_still_works_without_a_gpu() -> None:
    assert "torch.cuda.is_available()" in GPU_CHECK
    assert "only the previews need the GPU" in GPU_CHECK
    compile(GPU_CHECK, "<gpu check>", "exec")


def test_without_python_the_plan_says_what_to_install(paths: RuntimePaths, source: Path) -> None:
    plan = plan_install(paths, request_for(source, python=None))
    assert plan.problems == (NO_PYTHON_MESSAGE,)
    assert not plan.ready
    assert keys(plan) == ALL_KEYS  # still shown, so the user sees what would be done
    assert "3.12" in NO_PYTHON_MESSAGE
    assert "python3-venv" in NO_PYTHON_MESSAGE


def test_without_git_the_plan_says_what_to_install(paths: RuntimePaths, source: Path) -> None:
    plan = plan_install(paths, request_for(source, git=None))
    assert plan.problems == (NO_GIT_MESSAGE,)
    assert "sudo apt install git" in NO_GIT_MESSAGE


def test_missing_tools_do_not_matter_when_their_steps_are_done(
    paths: RuntimePaths, source: Path
) -> None:
    installed(paths, source)
    plan = plan_install(paths, request_for(source, python=None, git=None, app_version="0.2.0"))
    assert keys(plan) == ("app", "verify")
    assert plan.ready


def test_a_source_folder_without_the_project_file_is_a_problem(
    paths: RuntimePaths, tmp_path: Path
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    plan = plan_install(paths, request_for(empty))
    assert len(plan.problems) == 1
    assert APP_SOURCE_MESSAGE in plan.problems[0]
    assert repr(str(empty)) in plan.problems[0]


def test_python_candidates_start_from_the_oldest_supported() -> None:
    assert MIN_PYTHON == (3, 12)
    assert PYTHON_CANDIDATES[:3] == ("python3.12", "python3.13", "python3.14")


def test_steps_and_plans_cannot_be_changed(paths: RuntimePaths, source: Path) -> None:
    plan = plan_install(paths, request_for(source))
    with pytest.raises(AttributeError):
        plan.steps = ()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        plan.steps[0].key = "x"  # type: ignore[misc]


def test_every_python_command_is_isolated_from_the_folder_it_runs_in(
    paths: RuntimePaths, source: Path
) -> None:
    for planned in plan_install(paths, request_for(source)).steps:
        if not planned.key.startswith("sd_scripts"):
            assert planned.command[1] == "-I", planned.key


def test_every_step_has_a_title_and_runs_inside_the_data_folder(
    paths: RuntimePaths, source: Path
) -> None:
    for planned in plan_install(paths, request_for(source)).steps:
        assert planned.title
        assert planned.command
        assert planned.working_dir.is_relative_to(paths.root)


def test_the_planner_needs_only_the_standard_library() -> None:
    code = (
        "import sys; import anima_merger.bootstrap.plan; "
        "tops = {name.partition('.')[0] for name in sys.modules}; "
        "print(sorted(tops - set(sys.stdlib_module_names) - {'anima_merger', '__main__'}))"
    )
    done = subprocess.run(
        [sys.executable, "-S", "-c", f"import sys; sys.path.insert(0, {SRC!r}); {code}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"
