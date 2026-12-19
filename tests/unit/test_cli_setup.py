"""The `setup` command: where things are, what is missing, and the installation itself."""

import json
import stat
import sys
from pathlib import Path

import pytest

from anima_merger import cli_setup
from anima_merger.bootstrap import install_temp, session
from anima_merger.bootstrap.hardware import Gpu, Hardware
from anima_merger.bootstrap.lock import install_lock
from anima_merger.bootstrap.plan import InstallPlan, InstallRequest, InstallStep
from anima_merger.cli import main
from anima_merger.runtime import data_dir_access
from anima_merger.runtime.paths import RuntimePaths

PYTHON = sys.executable
RTX = Gpu(0, "NVIDIA GeForce RTX 3060", 12288)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch home: the settings, the data folder and the tools are never the real ones."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    monkeypatch.setattr(cli_setup, "find_python", lambda: "/usr/bin/python3.12")
    monkeypatch.setattr(cli_setup, "find_git", lambda: "/usr/bin/git")
    monkeypatch.setattr(cli_setup, "detect_hardware", lambda folder: Hardware((RTX,), 400 * 10**9))
    return tmp_path


def data_dir(home: Path) -> Path:
    return home / "share" / "anima-merger-studio"


def settings_path(home: Path) -> Path:
    return home / "config" / "anima-merger-studio" / "settings.json"


def fake_plan(monkeypatch: pytest.MonkeyPatch, *steps: InstallStep, problems: tuple[str, ...] = ()):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(
        cli_setup, "plan_install", lambda paths, request: InstallPlan(steps, problems)
    )


def python_step(folder: Path, key: str, code: str) -> InstallStep:
    marker = folder / "markers" / f"{key}.stamp"
    return InstallStep(key, f"Step {key}", (PYTHON, "-c", code), folder, marker, "done")


def test_check_shows_the_places_and_every_missing_step(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "--check"]) == 0

    out = capsys.readouterr().out
    assert f"Settings file: {settings_path(home)}" in out
    assert f"Data folder:   {data_dir(home)}" in out
    assert "Missing steps (8):" in out
    assert "Create the Python environment of the app" in out
    assert "Check that torch sees the GPU" in out
    assert "Nothing was installed (--check)" in out


def test_check_shows_the_hardware(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["setup", "--check"])
    out = capsys.readouterr().out
    assert "Graphics card: 0: NVIDIA GeForce RTX 3060, 12.0 GB of memory" in out
    assert "Free space:    400.0 GB" in out


def test_too_little_disk_space_stops_the_setup_before_anything_is_created(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_setup, "detect_hardware", lambda folder: Hardware((RTX,), 10**9))
    root = data_dir(home)
    fake_plan(monkeypatch, python_step(root, "requirements", "pass"))

    assert main(["setup"]) == 1

    assert "only 1.0 GB are free" in capsys.readouterr().err
    assert not root.exists()


def test_without_a_card_the_setup_warns_and_goes_on(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_setup, "detect_hardware", lambda folder: Hardware(None, None))
    fake_plan(monkeypatch, python_step(data_dir(home), "requirements", "pass"))

    assert main(["setup"]) == 0

    assert "No NVIDIA graphics card was found" in capsys.readouterr().err


def test_on_a_system_that_was_not_tried_the_user_is_told(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_setup, "_PLATFORM", "darwin")
    monkeypatch.setenv("HOME", str(home))
    fake_plan(monkeypatch)
    assert main(["setup", "--check"]) == 0
    assert "has been tried only on Linux" in capsys.readouterr().err


def test_check_writes_nothing(home: Path) -> None:
    main(["setup", "--check", "--data-dir", str(home / "elsewhere")])
    assert sorted(p.name for p in home.iterdir()) == []


def test_check_reports_the_missing_tools(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_setup, "find_python", lambda: None)
    monkeypatch.setattr(cli_setup, "find_git", lambda: None)

    assert main(["setup", "--check"]) == 0

    out = capsys.readouterr().out
    assert "Problems (2):" in out
    assert "No usable Python found" in out
    assert "git not found" in out


def test_check_on_a_complete_install_says_so(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_plan(monkeypatch)
    monkeypatch.setattr(cli_setup, "gpu_check_pending", lambda paths: False)
    assert main(["setup", "--check"]) == 0
    out = capsys.readouterr().out
    assert "Nothing is missing" in out
    assert "GPU check: passed" in out


def test_the_variable_chooses_the_data_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(home / "from-env"))
    main(["setup", "--check"])
    out = capsys.readouterr().out
    assert f"Data folder:   {home / 'from-env'} (from the variable ANIMA_MERGER_DATA_DIR)" in out


def test_setup_runs_the_steps_and_writes_a_log(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = data_dir(home)
    fake_plan(
        monkeypatch,
        python_step(root, "one", "print('hello from one')"),
        python_step(root, "two", "print('hello from two')"),
    )

    assert main(["setup"]) == 0

    out = capsys.readouterr().out
    assert "[1/2] Step one" in out
    assert "    hello from one" in out
    assert "[2/2] Step two" in out
    assert "Installation completed." in out
    assert (root / "markers" / "two.stamp").read_text() == "done\n"
    logs = list((root / "logs").glob("setup-*.log"))
    assert len(logs) == 1
    log = logs[0].read_text(encoding="utf-8")
    assert "[1/2] Step one" in log
    assert f"$ {PYTHON} -c" in log
    assert "hello from two" in log
    assert f"Log: {logs[0]}" in out


def test_the_steps_keep_their_caches_in_the_data_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = data_dir(home)
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    code = "import os; print(os.environ['PIP_CACHE_DIR'], os.environ['XDG_CACHE_HOME'])"
    fake_plan(monkeypatch, python_step(root, "one", code))

    assert main(["setup"]) == 0

    assert f"    {root / 'cache' / 'pip'} {root / 'cache'}" in capsys.readouterr().out


def test_the_steps_keep_their_temporary_files_in_the_data_folder_not_in_tmp(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    root = data_dir(home)
    monkeypatch.setenv("TMPDIR", str(home / "system-tmp"))
    code = (
        "import os, tempfile; "
        "print('temp:', tempfile.gettempdir(), os.path.isdir(os.environ['TMP']))"
    )
    fake_plan(monkeypatch, python_step(root, "one", code))

    # Act
    assert main(["setup"]) == 0

    # Assert: the step saw the folder; it is gone once the installation ended
    assert f"    temp: {root / 'tmp'} True" in capsys.readouterr().out
    assert not (root / "tmp").exists()


def test_the_temporary_folder_is_removed_when_a_step_fails(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    root = data_dir(home)
    code = (
        "import os; open(os.path.join(os.environ['TMPDIR'], 'half'), 'w').close(); "
        "raise SystemExit(3)"
    )
    fake_plan(monkeypatch, python_step(root, "bad", code))

    # Act
    assert main(["setup"]) == 1

    # Assert
    assert not (root / "tmp").exists()


def test_a_tmp_folder_of_the_user_stops_the_setup_untouched_and_the_log_says_why(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    root = data_dir(home)
    (root / "tmp").mkdir(parents=True)
    (root / "tmp" / "notes.txt").write_text("mine")
    fake_plan(monkeypatch, python_step(root, "one", "print('ran')"))

    # Act
    assert main(["setup"]) == 1

    # Assert
    captured = capsys.readouterr()
    assert "did not make" in captured.err
    assert "ran" not in captured.out
    assert (root / "tmp" / "notes.txt").read_text() == "mine"
    (log,) = (root / "logs").glob("setup-*.log")
    assert "did not make" in log.read_text()


def test_a_temporary_folder_left_at_the_end_is_named_on_screen_and_in_the_log(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    root = data_dir(home)
    fake_plan(monkeypatch, python_step(root, "one", "pass"))

    def refuse(path: Path) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(install_temp, "remove_path", refuse)

    # Act
    assert main(["setup"]) == 0

    # Assert
    assert "delete it by hand" in capsys.readouterr().out
    (log,) = (root / "logs").glob("setup-*.log")
    assert "delete it by hand" in log.read_text()


def test_setup_with_nothing_to_do_says_so(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_plan(monkeypatch)
    assert main(["setup"]) == 0
    assert "Nothing to install" in capsys.readouterr().out
    assert not data_dir(home).exists()


def test_setup_refuses_a_plan_with_problems_before_creating_anything(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_plan(monkeypatch, python_step(data_dir(home), "one", "pass"), problems=("git not found.",))

    assert main(["setup"]) == 1

    assert "git not found." in capsys.readouterr().err
    assert not data_dir(home).exists()


def test_a_failed_step_is_exit_code_1_with_the_log_named(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_plan(monkeypatch, python_step(data_dir(home), "bad", "raise SystemExit(4)"))

    assert main(["setup"]) == 1

    captured = capsys.readouterr()
    assert "exit code 4" in captured.err
    assert "setup-" in captured.err  # the log to look at
    assert "Installation completed." not in captured.out


def test_a_failed_gpu_check_still_completes_the_installation(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = data_dir(home)
    fake_plan(
        monkeypatch,
        python_step(root, "app", "pass"),
        python_step(root, "verify", "raise SystemExit('no GPU here')"),
    )

    assert main(["setup"]) == 0

    captured = capsys.readouterr()
    assert "no GPU here" in captured.out
    assert "The installation is complete, but the GPU check did not pass" in captured.err
    assert "only the previews need the GPU" in captured.err
    assert not (root / "markers" / "verify.stamp").exists()


def test_data_dir_is_saved_in_the_settings_and_used(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chosen = home / "big disk" / "data"
    fake_plan(monkeypatch, python_step(chosen, "one", "pass"))

    assert main(["setup", "--data-dir", str(chosen)]) == 0

    assert json.loads(settings_path(home).read_text())["data_dir"] == str(chosen)
    assert (chosen / "markers" / "one.stamp").exists()
    assert f"Data folder:   {chosen} (from --data-dir)" in capsys.readouterr().out


def test_a_relative_data_dir_is_taken_from_the_current_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    monkeypatch.chdir(home)
    assert main(["setup", "--data-dir", "my-data"]) == 0
    assert json.loads(settings_path(home).read_text())["data_dir"] == str(home / "my-data")


def test_data_dir_together_with_the_variable_is_refused(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(home / "from-env"))
    fake_plan(monkeypatch)

    assert main(["setup", "--data-dir", str(home / "chosen")]) == 1

    assert "--data-dir cannot be used while the variable" in capsys.readouterr().err
    assert not settings_path(home).exists()


def test_a_refused_data_dir_is_not_saved(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocker = home / "file"
    blocker.write_text("x")
    fake_plan(monkeypatch, python_step(blocker / "data", "one", "pass"))

    assert main(["setup", "--data-dir", str(blocker / "data")]) == 1

    assert not settings_path(home).exists()


def test_a_data_dir_is_not_saved_when_a_tool_is_missing(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen = home / "chosen"
    fake_plan(monkeypatch, python_step(chosen, "one", "pass"), problems=("git not found.",))

    assert main(["setup", "--data-dir", str(chosen)]) == 1

    assert not settings_path(home).exists()
    assert not chosen.exists()


def test_a_complete_install_in_a_folder_others_may_write_is_refused_and_not_saved(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "ext4")
    fake_plan(monkeypatch)
    chosen = home / "chosen"
    chosen.mkdir()
    chosen.chmod(0o777)
    try:
        assert main(["setup", "--data-dir", str(chosen)]) == 1
        assert main(["setup", "--check", "--data-dir", str(chosen)]) == 1
    finally:
        chosen.chmod(0o700)
    assert "other users of this computer may write" in capsys.readouterr().err
    assert not settings_path(home).exists()


def test_a_complete_install_shows_the_warning_of_its_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "exfat")
    fake_plan(monkeypatch)
    root = data_dir(home)
    root.mkdir(parents=True)
    root.chmod(0o777)
    try:
        assert main(["setup"]) == 0
        assert main(["setup", "--check"]) == 0
    finally:
        root.chmod(0o700)
    assert capsys.readouterr().err.count("other users of this computer may write") == 2


def test_a_data_dir_with_a_complete_install_is_saved(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_plan(monkeypatch)
    assert main(["setup", "--data-dir", str(home / "chosen")]) == 0
    assert json.loads(settings_path(home).read_text())["data_dir"] == str(home / "chosen")


def test_a_gpu_check_that_could_not_be_recorded_is_a_failure(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The check passed (exit code 0) but its marker cannot be written: not "no GPU".
    root = data_dir(home)
    blocked = InstallStep(
        "verify", "Step verify", (PYTHON, "-c", "pass"), root, root / "work" / "x" / "v.stamp"
    )
    fake_plan(monkeypatch, blocked)
    (root / "work").mkdir(parents=True)
    (root / "work" / "x").write_text("a file where the folder should be")

    assert main(["setup"]) == 1

    captured = capsys.readouterr()
    assert "marker could not be written" in captured.err
    assert "GPU check did not pass" not in captured.err


def test_a_gpu_check_that_cannot_start_is_a_failure(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = data_dir(home)
    fake_plan(monkeypatch, InstallStep("verify", "Step verify", (str(root / "no-python"),), root))
    assert main(["setup"]) == 1
    assert "could not be started" in capsys.readouterr().err


def test_a_second_setup_in_the_same_folder_is_refused(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = data_dir(home)
    fake_plan(monkeypatch, python_step(root, "one", "open('ran.txt', 'w')"))
    root.mkdir(parents=True)

    with install_lock(RuntimePaths(root)):
        assert main(["setup"]) == 1

    assert "another setup is running" in capsys.readouterr().err
    assert not (root / "ran.txt").exists()


def test_the_log_is_private_and_never_an_existing_file(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = data_dir(home)
    victim = home / "victim.txt"
    victim.write_text("keep")
    (root / "logs").mkdir(parents=True)
    monkeypatch.setattr(session, "_log_stem", lambda: "setup-fixed")
    (root / "logs" / "setup-fixed.log").symlink_to(victim)
    (root / "logs" / "setup-fixed-2.log").write_text("an older log")
    fake_plan(monkeypatch, python_step(root, "one", "print('hello')"))

    assert main(["setup"]) == 0

    assert victim.read_text() == "keep"
    assert (root / "logs" / "setup-fixed-2.log").read_text() == "an older log"
    log = root / "logs" / "setup-fixed-3.log"
    assert "hello" in log.read_text()
    assert stat.S_IMODE(log.stat().st_mode) == 0o600


def test_when_every_log_name_is_taken_the_setup_says_so(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = data_dir(home)
    monkeypatch.setattr(session, "_LOG_ATTEMPTS", 2)
    monkeypatch.setattr(session, "_log_stem", lambda: "setup-fixed")
    (root / "logs").mkdir(parents=True)
    (root / "logs" / "setup-fixed.log").write_text("")
    (root / "logs" / "setup-fixed-2.log").write_text("")
    fake_plan(monkeypatch, python_step(root, "one", "pass"))

    assert main(["setup"]) == 1

    assert "a new log file could not be created" in capsys.readouterr().err


def test_reinstall_app_is_passed_to_the_planner(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[InstallRequest] = []

    def plan(paths: object, request: InstallRequest) -> InstallPlan:
        seen.append(request)
        return InstallPlan((), ())

    monkeypatch.setattr(cli_setup, "plan_install", plan)
    main(["setup", "--reinstall-app"])
    main(["setup"])
    assert [request.reinstall_app for request in seen] == [True, False]
    assert seen[0].python == "/usr/bin/python3.12"
    assert (seen[0].app_source / "pyproject.toml").is_file()


def test_a_broken_settings_file_stops_the_setup(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings_path(home).parent.mkdir(parents=True)
    settings_path(home).write_text("{broken")
    assert main(["setup"]) == 1
    assert "not valid JSON" in capsys.readouterr().err


def test_warnings_about_the_data_folder_are_shown(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = data_dir(home)
    root.mkdir(parents=True)
    root.chmod(0o777)
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "exfat")
    fake_plan(monkeypatch, python_step(root, "one", "pass"))

    assert main(["setup"]) == 0

    assert "other users of this computer may write" in capsys.readouterr().err
    root.chmod(0o700)


def test_ctrl_c_is_exit_code_130_and_says_how_to_resume(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(plan: object, **options: object) -> None:
        raise KeyboardInterrupt

    fake_plan(monkeypatch, python_step(data_dir(home), "one", "pass"))
    monkeypatch.setattr(session, "run_plan", interrupted)

    assert main(["setup"]) == 130

    assert "resume" in capsys.readouterr().err


def test_output_with_escape_codes_is_shown_safe(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = "import sys; sys.stdout.buffer.write(b'\\x1b[31mred\\n')"
    fake_plan(monkeypatch, python_step(data_dir(home), "one", code))
    main(["setup"])
    assert "\x1b" not in capsys.readouterr().out


def test_the_help_explains_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["setup", "--help"]) == 0
    out = capsys.readouterr().out
    for word in ("--check", "--reinstall-app", "--data-dir", "ANIMA_MERGER_DATA_DIR", "resume"):
        assert word in out
