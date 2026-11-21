"""The runtime part of the Runtime and models window: places, hardware, missing steps, advice."""

from pathlib import Path

import pytest

from anima_merger.bootstrap.hardware import Gpu, Hardware
from anima_merger.bootstrap.plan import InstallPlan, InstallStep
from anima_merger.runtime.data_dir import DataDirError
from anima_merger.runtime.model_check import ModelState
from anima_merger.runtime.settings import Settings, SettingsError, save_settings
from anima_merger.viewmodel import runtime_state
from anima_merger.viewmodel.runtime_state import (
    SETUP_COMMAND,
    Probes,
    RuntimeReport,
    hardware_lines,
    install_lines,
    place_lines,
    read_runtime,
    setup_advice,
)

RTX = Gpu(0, "NVIDIA GeForce RTX 3060", 12288)
WITH_CARD = Hardware((RTX,), 400 * 10**9)
PLATFORM = "linux"


def probes(hardware: Hardware = WITH_CARD) -> Probes:
    return Probes(lambda: "/usr/bin/python3.12", lambda: "/usr/bin/git", lambda _folder: hardware)


def env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "share")}


def settings_path(tmp_path: Path) -> Path:
    return tmp_path / "config" / "anima-merger-studio" / "settings.json"


def step(key: str, title: str = "Some step") -> InstallStep:
    return InstallStep(key, title, ("true",), Path("/"))


def report(
    tmp_path: Path,
    *,
    steps: tuple[InstallStep, ...] = (),
    problems: tuple[str, ...] = (),
    gpu_check_passed: bool = True,
    hardware: Hardware = WITH_CARD,
) -> RuntimeReport:
    return RuntimeReport(
        settings_path=tmp_path / "settings.json",
        data_dir=tmp_path / "data",
        data_dir_origin=runtime_state.ORIGIN_DEFAULT,
        hardware=hardware,
        plan=InstallPlan(steps, problems),
        gpu_check_passed=gpu_check_passed,
        warnings=(),
        models=(),
    )


def test_a_fresh_home_is_read_without_creating_anything(tmp_path: Path) -> None:
    result = read_runtime(settings_path(tmp_path), PLATFORM, env(tmp_path), tmp_path, probes())

    assert result.data_dir == tmp_path / "share" / "anima-merger-studio"
    assert result.data_dir_origin == runtime_state.ORIGIN_DEFAULT
    assert result.plan.install_steps  # nothing installed yet
    assert {item.key for item in result.plan.steps} <= set(runtime_state.STEP_TITLES)
    assert not result.gpu_check_passed
    assert [entry.state for entry in result.models] == [ModelState.MISSING, ModelState.MISSING]
    assert not (tmp_path / "share").exists() and not (tmp_path / "config").exists()


def test_the_data_folder_of_the_settings_and_of_the_variable(tmp_path: Path) -> None:
    path = settings_path(tmp_path)
    save_settings(path, Settings(data_dir=tmp_path / "big"))

    saved = read_runtime(path, PLATFORM, env(tmp_path), tmp_path, probes())
    variable = read_runtime(
        path,
        PLATFORM,
        {**env(tmp_path), "ANIMA_MERGER_DATA_DIR": str(tmp_path / "var")},
        tmp_path,
        probes(),
    )

    assert (saved.data_dir, saved.data_dir_origin) == (
        tmp_path / "big",
        runtime_state.ORIGIN_SETTINGS,
    )
    assert (variable.data_dir, variable.data_dir_origin) == (
        tmp_path / "var",
        runtime_state.ORIGIN_VARIABLE,
    )


def test_settings_that_cannot_be_read_stop_the_report(tmp_path: Path) -> None:
    path = settings_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(SettingsError):
        read_runtime(path, PLATFORM, env(tmp_path), tmp_path, probes())


def test_a_data_folder_that_must_not_be_used_stops_the_report(tmp_path: Path) -> None:
    bad = {**env(tmp_path), "ANIMA_MERGER_DATA_DIR": "relative/folder"}

    with pytest.raises(DataDirError):
        read_runtime(settings_path(tmp_path), PLATFORM, bad, tmp_path, probes())


def test_the_files_found_on_disk_are_part_of_the_report(tmp_path: Path) -> None:
    from anima_merger.runtime.model_catalog import VAE

    krita = tmp_path / "share" / "krita" / "ai_diffusion" / "server" / "models" / "vae"
    krita.mkdir(parents=True)
    found = krita / VAE.filename
    with found.open("wb") as handle:
        handle.truncate(VAE.size)

    result = read_runtime(settings_path(tmp_path), PLATFORM, env(tmp_path), tmp_path, probes())

    vae = next(entry for entry in result.models if entry.model.key == VAE.key)
    assert vae.found == (found,)


@pytest.mark.parametrize(
    ("origin", "words"),
    [
        (runtime_state.ORIGIN_DEFAULT, "the default"),
        (runtime_state.ORIGIN_SETTINGS, "from the settings file"),
        (runtime_state.ORIGIN_VARIABLE, "ANIMA_MERGER_DATA_DIR"),
    ],
)
def test_the_places_say_where_the_data_folder_comes_from(
    tmp_path: Path, origin: str, words: str
) -> None:
    from dataclasses import replace

    lines = place_lines(replace(report(tmp_path), data_dir_origin=origin))

    assert str(tmp_path / "settings.json") in lines[0]
    assert str(tmp_path / "data") in lines[1] and words in lines[1]


@pytest.mark.parametrize(
    ("hardware", "card", "free"),
    [
        (Hardware((RTX,), 400 * 10**9), "0: NVIDIA GeForce RTX 3060, 12.0 GB", "400.0 GB"),
        (Hardware((Gpu(1, "Card", None),), None), "1: Card, memory not known", "not known"),
        (Hardware((), 10**9), "none found", "1.0 GB"),
        (Hardware(None, 10**9), "not known", "1.0 GB"),
    ],
)
def test_the_hardware_in_words(tmp_path: Path, hardware: Hardware, card: str, free: str) -> None:
    lines = hardware_lines(report(tmp_path, hardware=hardware))

    assert card in lines[0]
    assert free in lines[1]


def test_a_complete_runtime_says_nothing_is_missing(tmp_path: Path) -> None:
    lines = install_lines(report(tmp_path))

    assert "Nothing is missing" in lines[0]
    assert "passed" in lines[-1]
    assert setup_advice(report(tmp_path)) == ""


def test_the_missing_steps_are_named_in_the_language_of_the_window(tmp_path: Path) -> None:
    missing = report(tmp_path, steps=(step("sd_scripts_fetch"), step("unknown", "Odd step")))

    lines = install_lines(missing)

    assert any("sd-scripts" in line for line in lines)
    assert any("Odd step" in line for line in lines)
    advice = setup_advice(missing)
    assert "launcher.py" in advice and SETUP_COMMAND in advice


def test_the_problems_of_the_plan_are_shown_with_the_steps(tmp_path: Path) -> None:
    lines = install_lines(report(tmp_path, steps=(step("venv"),), problems=("git not found",)))

    assert any("git not found" in line for line in lines)


def test_only_the_gpu_check_missing_has_its_own_advice(tmp_path: Path) -> None:
    pending = report(tmp_path, steps=(step("verify"),), gpu_check_passed=False)

    lines = install_lines(pending)
    advice = setup_advice(pending)

    assert "Nothing is missing" in lines[0]
    assert "not passed" in lines[-1]
    assert SETUP_COMMAND in advice and "launcher.py" not in advice


@pytest.mark.parametrize(
    "key",
    [
        "venv",
        "pip",
        "sd_scripts_init",
        "sd_scripts_fetch",
        "sd_scripts_checkout",
        "requirements",
        "app",
        "verify",
    ],
)
def test_every_step_of_the_planner_has_a_title(key: str) -> None:
    assert key in runtime_state.STEP_TITLES
