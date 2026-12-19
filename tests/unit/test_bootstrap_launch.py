"""What the launcher does: complete the runtime, then start the app from its venv."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from anima_merger.bootstrap import launch as launch_module
from anima_merger.bootstrap.hardware import Gpu, Hardware
from anima_merger.bootstrap.launch import CANCELLED, app_command, launch
from anima_merger.bootstrap.menu_entry import ICON_FILE
from anima_merger.bootstrap.plan import InstallPlan, InstallStep
from anima_merger.runtime import data_dir_access
from anima_merger.runtime.cache_env import cache_environment
from anima_merger.runtime.paths import RuntimePaths

PYTHON = sys.executable
REPO = Path(__file__).parents[2]


class Screen:
    def __init__(self) -> None:
        self.out: list[str] = []
        self.err: list[str] = []
        self.commands: list[tuple[str, ...]] = []
        self.environments: list[dict[str, str]] = []

    def run_app(self, command: object, environment: object) -> int:
        self.commands.append(tuple(command))  # type: ignore[arg-type]
        self.environments.append(dict(environment))  # type: ignore[call-overload]
        return 7


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(launch_module, "find_python", lambda: "/usr/bin/python3.12")
    monkeypatch.setattr(launch_module, "find_git", lambda: "/usr/bin/git")
    card = Gpu(0, "RTX 3060", 12288)
    monkeypatch.setattr(launch_module, "detect_hardware", lambda folder: Hardware((card,), 10**12))
    return tmp_path


def app_folder(home: Path) -> Path:
    return home / "app"


def data_dir(home: Path) -> Path:
    return app_folder(home) / "data"


def fake_plan(monkeypatch: pytest.MonkeyPatch, *steps: InstallStep, problems: tuple[str, ...] = ()):  # type: ignore[no-untyped-def]
    plan = InstallPlan(steps, problems)
    monkeypatch.setattr(launch_module, "plan_install", lambda paths, request: plan)


def python_step(folder: Path, key: str, code: str) -> InstallStep:
    marker = folder / "markers" / f"{key}.stamp"
    return InstallStep(key, f"Step {key}", (PYTHON, "-c", code), folder, marker, "done")


def start(home: Path, screen: Screen, *arguments: str, **environment: str) -> int:
    return launch(
        arguments,
        app_folder(home),
        environment,
        home,
        platform="linux",
        run_app=screen.run_app,
        out=screen.out.append,
        err=screen.err.append,
    )


def test_a_complete_runtime_only_starts_the_app(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    screen = Screen()

    assert start(home, screen, "inspect", "model.safetensors") == 7

    python = str(data_dir(home) / "venv" / "bin" / "python")
    assert screen.commands == [(python, "-I", "-m", "anima_merger", "inspect", "model.safetensors")]
    assert screen.out == []
    assert screen.err == []
    assert not data_dir(home).exists()


def test_the_launcher_without_arguments_starts_the_app_without_arguments(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The app alone opens the window when there is a display (see cli.main).
    fake_plan(monkeypatch)
    screen = Screen()

    assert start(home, screen) == 7

    python = str(data_dir(home) / "venv" / "bin" / "python")
    assert screen.commands == [(python, "-I", "-m", "anima_merger")]


def test_the_app_command_is_isolated_from_the_current_folder() -> None:
    paths = RuntimePaths(Path("/data"), platform="linux")
    assert app_command(paths, ["setup", "--check"]) == (
        "/data/venv/bin/python",
        "-I",
        "-m",
        "anima_merger",
        "setup",
        "--check",
    )


def test_missing_steps_are_installed_before_the_app_starts(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = data_dir(home)
    fake_plan(monkeypatch, python_step(root, "app", "print('installing')"))
    screen = Screen()

    assert start(home, screen) == 7

    assert screen.out[0] == f"Installing what the app needs in {str(root)!r} (1 steps)."
    assert "[1/1] Step app" in screen.out
    assert "    installing" in screen.out
    assert (root / "markers" / "app.stamp").exists()
    assert len(list((root / "logs").glob("setup-*.log"))) == 1
    assert len(screen.commands) == 1


def test_only_the_gpu_check_missing_does_not_install_again(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without a usable card the check fails every time: the app must start all the same.
    fake_plan(monkeypatch, python_step(data_dir(home), "verify", "raise SystemExit(1)"))
    screen = Screen()
    assert start(home, screen) == 7
    assert screen.out == []
    assert not data_dir(home).exists()


def test_a_failed_gpu_check_during_the_install_still_starts_the_app(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = data_dir(home)
    fake_plan(
        monkeypatch,
        python_step(root, "app", "pass"),
        python_step(root, "verify", "raise SystemExit('no GPU')"),
    )
    screen = Screen()

    assert start(home, screen) == 7

    assert any("GPU check did not pass" in line for line in screen.err)
    assert len(screen.commands) == 1


def test_a_data_folder_others_may_write_is_never_run(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Complete when it was installed, opened up later: the venv inside must not be started.
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "ext4")
    fake_plan(monkeypatch)
    root = data_dir(home)
    root.mkdir(parents=True)
    root.chmod(0o777)
    screen = Screen()
    try:
        assert start(home, screen) == 1
    finally:
        root.chmod(0o700)
    assert screen.commands == []
    assert "other users of this computer may write" in screen.err[-1]


def test_a_venv_that_became_a_link_is_never_run(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    root = data_dir(home)
    (home / "elsewhere").mkdir()
    root.mkdir(parents=True)
    (root / "venv").symlink_to(home / "elsewhere")
    screen = Screen()
    assert start(home, screen) == 1
    assert screen.commands == []
    assert "is a link" in screen.err[-1]


def test_a_warning_about_the_data_folder_is_shown_at_each_start(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "exfat")
    fake_plan(monkeypatch)
    root = data_dir(home)
    root.mkdir(parents=True)
    root.chmod(0o777)
    screen = Screen()
    try:
        assert start(home, screen) == 7
    finally:
        root.chmod(0o700)
    assert screen.err[0].startswith("Warning: ")
    assert len(screen.commands) == 1


def test_a_failed_step_does_not_start_the_app(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_plan(monkeypatch, python_step(data_dir(home), "app", "raise SystemExit(3)"))
    screen = Screen()

    assert start(home, screen) == 1

    assert screen.commands == []
    assert "exit code 3" in screen.err[-1]
    assert screen.err[-1].startswith("Error: ")
    assert "Log: " in screen.err[-1]


def test_a_missing_tool_is_an_error_before_anything_is_created(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch, python_step(data_dir(home), "app", "pass"), problems=("git not found.",))
    screen = Screen()
    assert start(home, screen) == 1
    assert "git not found." in screen.err[-1]
    assert not data_dir(home).exists()


def test_warnings_are_shown_before_the_install(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch_module, "detect_hardware", lambda folder: Hardware(None, None))
    fake_plan(monkeypatch, python_step(data_dir(home), "requirements", "pass"))
    screen = Screen()
    assert start(home, screen) == 7
    assert screen.err[0].startswith("Warning: No NVIDIA graphics card was found")


def test_the_data_folder_comes_from_the_variable_or_the_settings(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    settings = data_dir(home) / "config" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text('{"version": 1, "data_dir": "/saved/data"}')
    screen = Screen()

    start(home, screen)
    start(home, screen, ANIMA_MERGER_DATA_DIR="/from/env")

    assert screen.commands[0][0] == "/saved/data/venv/bin/python"
    assert screen.commands[1][0] == "/from/env/venv/bin/python"


def test_broken_settings_stop_the_launch_with_what_to_do(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    settings = data_dir(home) / "config" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text("{broken")
    screen = Screen()
    assert start(home, screen) == 1
    assert "not valid JSON" in screen.err[-1]
    assert screen.commands == []


def test_ctrl_c_during_the_install_or_the_app_is_exit_code_130(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    screen = Screen()

    def interrupted(command: object, environment: object) -> int:
        raise KeyboardInterrupt

    code = launch(
        (), app_folder(home), {}, home, platform="linux", run_app=interrupted, err=screen.err.append
    )

    assert code == 130
    assert screen.err == [CANCELLED]


def test_the_real_plan_is_asked_for_this_app(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def plan(paths: RuntimePaths, request: object) -> InstallPlan:
        seen.append((paths, request))
        return InstallPlan((), ())

    monkeypatch.setattr(launch_module, "plan_install", plan)
    start(home, Screen())
    paths, request = seen[0]
    assert paths.root == data_dir(home)
    assert request.app_source == app_folder(home)  # type: ignore[attr-defined]
    assert request.python == "/usr/bin/python3.12"  # type: ignore[attr-defined]
    assert request.reinstall_app is False  # type: ignore[attr-defined]


def test_the_default_writers_and_runner_use_the_real_streams(
    capsys: pytest.CaptureFixture[str],
) -> None:
    launch_module._stdout("to out")
    launch_module._stderr("to err")
    captured = capsys.readouterr()
    assert captured.out == "to out\n"
    assert captured.err == "to err\n"
    code = "import os, sys; sys.exit(int(os.environ['X_CODE']))"
    assert launch_module._run_app([PYTHON, "-c", code], {"X_CODE": "5"}) == 5


def test_the_launch_modules_need_only_the_standard_library() -> None:
    code = (
        "import sys; import anima_merger.bootstrap.launch; "
        "tops = {name.partition('.')[0] for name in sys.modules}; "
        "print(sorted(tops - set(sys.stdlib_module_names) - {'anima_merger', '__main__'}))"
    )
    src = str(REPO / "src")
    done = subprocess.run(
        [PYTHON, "-S", "-c", f"import sys; sys.path.insert(0, {src!r}); {code}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"


def test_the_launcher_script_starts_the_app_from_a_complete_runtime(tmp_path: Path) -> None:
    # A data folder whose markers say "complete" and whose venv Python is ours: the launcher
    # must find it through the variable and hand over the arguments.
    from anima_merger import __version__
    from anima_merger.bootstrap.plan import InstallRequest, plan_install

    paths = RuntimePaths(tmp_path / "data")
    for step in plan_install(paths, InstallRequest("python3", "git", REPO, __version__)).steps:
        if step.marker is not None:
            step.marker.parent.mkdir(parents=True, exist_ok=True)
            step.marker.write_text(step.stamp + "\n")
    (paths.sd_scripts_dir / "library").mkdir(parents=True)
    (paths.sd_scripts_dir / "library" / "anima_utils.py").write_text("")
    paths.venv_python.parent.mkdir(parents=True)
    # A stand-in for the venv Python: it hands its arguments to the interpreter of the tests.
    paths.venv_python.write_text(
        f"#!{PYTHON}\nimport os, sys\nos.execv({PYTHON!r}, [{PYTHON!r}, *sys.argv[1:]])\n"
    )
    paths.venv_python.chmod(0o755)
    environment = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "ANIMA_MERGER_DATA_DIR": str(paths.root),
    }

    done = subprocess.run(
        [PYTHON, str(REPO / "launcher.py"), "--version"],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"anima-merger {__version__}"


def test_the_launcher_refuses_an_old_python_with_what_to_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("launcher_under_test", REPO / "launcher.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.sys, "version_info", (3, 9, 1, "final", 0))

    assert module.main() == 1

    err = capsys.readouterr().err
    assert "needs Python 3.12 or newer, and this is Python 3.9" in err
    assert "python3-venv" in err


def test_the_app_is_told_its_folder_and_keeps_its_data_there(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    screen = Screen()

    start(home, screen, PATH="/usr/bin", ANIMA_MERGER_HOME="/elsewhere")

    assert screen.commands[0][0] == str(data_dir(home) / "venv" / "bin" / "python")
    (environment,) = screen.environments
    assert environment["PATH"] == "/usr/bin"
    assert environment["ANIMA_MERGER_HOME"] == str(app_folder(home))


def test_the_app_and_what_it_runs_keep_their_caches_in_the_data_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    screen = Screen()

    start(home, screen, XDG_CACHE_HOME="/home/someone/.cache")

    (environment,) = screen.environments
    expected = cache_environment(RuntimePaths(data_dir(home), "linux"))
    assert {name: environment[name] for name in expected} == expected
    assert environment["XDG_CACHE_HOME"] == str(data_dir(home) / "cache")


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, not root"
)
def test_an_app_folder_that_cannot_be_written_stops_before_anything_is_made(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch, python_step(data_dir(home), "requirements", "pass"))
    app_folder(home).mkdir()
    app_folder(home).chmod(0o555)
    screen = Screen()
    try:
        code = start(home, screen)
    finally:
        app_folder(home).chmod(0o755)

    assert code == 1
    assert "Copy the app" in screen.err[-1]
    assert screen.commands == []
    assert not data_dir(home).exists()


def test_a_data_folder_chosen_elsewhere_does_not_need_the_app_folder_writable(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    app_folder(home).mkdir()
    app_folder(home).chmod(0o555)  # proves the check is skipped (root ignores the mode)
    screen = Screen()
    try:
        code = start(home, screen, ANIMA_MERGER_DATA_DIR=str(home / "elsewhere"))
    finally:
        app_folder(home).chmod(0o755)

    assert code == 7


def from_the_menu(home: Path, screen: Screen, notes: list[str], *, interactive: bool) -> int:
    return launch(
        (),
        app_folder(home),
        {},
        home,
        platform="linux",
        run_app=screen.run_app,
        out=screen.out.append,
        err=screen.err.append,
        interactive=lambda: interactive,
        notify=notes.append,
    )


def test_an_install_without_a_terminal_is_told_on_the_desktop(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = data_dir(home)
    fake_plan(monkeypatch, python_step(root, "app", "print('installing')"))
    notes: list[str] = []

    assert from_the_menu(home, Screen(), notes, interactive=False) == 7

    assert len(notes) == 1
    assert "Installing" in notes[0]
    assert str(root / "logs") in notes[0]


def test_an_install_in_a_terminal_is_not_notified(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch, python_step(data_dir(home), "app", "print('installing')"))
    notes: list[str] = []

    assert from_the_menu(home, Screen(), notes, interactive=True) == 7

    assert notes == []


def test_a_complete_runtime_started_from_the_menu_is_not_notified(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    notes: list[str] = []

    assert from_the_menu(home, Screen(), notes, interactive=False) == 7

    assert notes == []


def test_an_error_without_a_terminal_is_told_on_the_desktop(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch, python_step(data_dir(home), "app", "raise SystemExit(3)"))
    notes: list[str] = []
    screen = Screen()

    assert from_the_menu(home, screen, notes, interactive=False) == launch_module.EXIT_FAILED

    assert notes[-1] == screen.err[-1]
    assert notes[-1].startswith("Error:")


def test_the_desktop_notice_uses_notify_send_when_there_is_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: calls.append((command, kw)))

    launch_module.desktop_notice("Installing")

    assert calls[0][0] == [
        "/usr/bin/notify-send",
        "--app-name=Anima Merger Studio",
        f"--icon={REPO / ICON_FILE}",
        "--",
        "Anima Merger Studio",
        "Installing",
    ]
    assert calls[0][1]["check"] is False
    assert calls[0][1]["timeout"]


def test_the_desktop_notice_is_skipped_without_notify_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("ran"))

    launch_module.desktop_notice("Installing")


@pytest.mark.parametrize("problem", [OSError("gone"), subprocess.TimeoutExpired("x", 1)])
def test_a_failing_desktop_notice_does_not_stop_the_launcher(
    monkeypatch: pytest.MonkeyPatch, problem: Exception
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/notify-send")

    def fail(*args: object, **kwargs: object) -> None:
        raise problem

    monkeypatch.setattr(subprocess, "run", fail)

    launch_module.desktop_notice("Installing")


def test_the_desktop_notice_shows_signs_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/notify-send")
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: calls.append(command))

    launch_module.desktop_notice("Error: <a> & b")

    assert calls[0][-1] == "Error: &lt;a&gt; &amp; b"


def test_a_file_system_error_is_a_clear_message_not_a_traceback(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*_: object) -> None:
        raise PermissionError(13, "Permission denied", str(data_dir(home)))

    monkeypatch.setattr(launch_module, "_ready_runtime", refused)
    notes: list[str] = []
    screen = Screen()

    assert from_the_menu(home, screen, notes, interactive=False) == launch_module.EXIT_FAILED

    assert screen.err[-1].startswith("Error:")
    assert str(data_dir(home)) in screen.err[-1]
    assert "Permission denied" in screen.err[-1]
    assert "start the app again" in screen.err[-1]
    assert notes == [screen.err[-1]]


def test_a_program_that_does_not_start_is_a_clear_message_in_the_terminal(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    notes: list[str] = []
    screen = Screen()

    def missing(command: object, environment: object) -> int:
        raise FileNotFoundError(2, "No such file or directory", "venv/bin/python")

    screen.run_app = missing  # type: ignore[method-assign]

    assert from_the_menu(home, screen, notes, interactive=True) == launch_module.EXIT_FAILED

    assert "venv/bin/python" in screen.err[-1]
    assert "No such file or directory" in screen.err[-1]
    assert notes == []
