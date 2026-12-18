"""The runtime is installed at the versions it was tested with (M5f2)."""

import hashlib
import re
import tomllib
from pathlib import Path

import pytest

from anima_merger.bootstrap import plan as plan_module
from anima_merger.bootstrap.plan import (
    CONSTRAINTS_FILE,
    EXTRA_PACKAGES,
    REQUIREMENTS_STAMP,
    SD_SCRIPTS_COMMIT,
    InstallRequest,
    plan_install,
    read_constraints,
    requirements_stamp,
)
from anima_merger.runtime.paths import RuntimePaths

ROOT = Path(__file__).resolve().parents[2]
_PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([A-Za-z0-9_.+\-]+)$")


def _pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in CONSTRAINTS_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = _PIN.match(line)
        assert match, line
        name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        assert name not in pins, name
        pins[name] = match.group(2)
    return pins


def test_the_constraints_file_ships_with_the_app() -> None:
    assert CONSTRAINTS_FILE.is_file()
    assert CONSTRAINTS_FILE.parent == ROOT / "src" / "anima_merger" / "bootstrap"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = project["tool"]["setuptools"]["package-data"]["anima_merger"]
    assert "bootstrap/*.txt" in package_data


@pytest.mark.parametrize("name", ["torch", "torchvision", "numpy", "bitsandbytes", "tensorboard"])
def test_the_packages_sd_scripts_leaves_loose_are_pinned(name: str) -> None:
    assert name in _pins()


def test_the_app_itself_is_not_pinned() -> None:
    assert "anima-merger" not in _pins()


def test_the_pins_agree_with_the_extra_packages() -> None:
    pins = _pins()
    for requirement in EXTRA_PACKAGES:
        if "==" in requirement:
            name, version = requirement.split("==")
            assert pins[name.lower()] == version, requirement


def test_the_pinned_pydantic_is_one_the_app_accepts() -> None:
    major, minor, *_ = (int(part) for part in _pins()["pydantic"].split("."))
    assert (major, minor) >= (2, 14)


def test_the_stamp_names_the_commit_the_extras_and_the_constraints() -> None:
    text = CONSTRAINTS_FILE.read_text(encoding="utf-8")
    pins = "\n".join(sorted(f"{name}=={version}" for name, version in _pins().items()))
    digest = hashlib.sha256(pins.encode()).hexdigest()[:16]
    assert requirements_stamp(text) == REQUIREMENTS_STAMP
    assert SD_SCRIPTS_COMMIT in REQUIREMENTS_STAMP
    assert all(name in REQUIREMENTS_STAMP for name in EXTRA_PACKAGES)
    assert f"constraints:{digest}" in REQUIREMENTS_STAMP


def test_other_constraints_give_another_stamp() -> None:
    text = CONSTRAINTS_FILE.read_text(encoding="utf-8")
    assert requirements_stamp(text) != requirements_stamp(text.replace("torch==", "torch==9"))


def test_comments_order_and_spelling_do_not_change_the_stamp() -> None:
    # Only the pins count: a new comment must not download torch again.
    text = CONSTRAINTS_FILE.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    other = "# another header\n\n" + "\n".join(reversed(lines)).replace("PySide6==", "pyside6==")
    assert requirements_stamp(other) == requirements_stamp(text)


def test_the_sd_scripts_project_is_not_pinned() -> None:
    # sd-scripts goes in as `-e .` (project `library`): a pin on it would conflict.
    assert "library" not in _pins()


def test_a_missing_constraints_file_is_a_problem_of_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plan_module, "CONSTRAINTS_FILE", tmp_path / "missing.txt")
    paths = RuntimePaths(tmp_path / "data", platform="linux")
    request = InstallRequest("python3", "git", ROOT, "0.1.0")

    plan = plan_install(paths, request)

    assert any("missing.txt" in problem for problem in plan.problems)
    assert not plan.ready


def test_the_constraints_are_no_problem_once_the_requirements_are_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = RuntimePaths(tmp_path / "data", platform="linux")
    request = InstallRequest("python3", "git", ROOT, "0.1.0")
    for done in plan_install(paths, request).steps:
        if done.marker is not None:
            done.marker.parent.mkdir(parents=True, exist_ok=True)
            done.marker.write_text(done.stamp)
    paths.venv_python.parent.mkdir(parents=True, exist_ok=True)
    paths.venv_python.write_text("")
    probe = paths.sd_scripts_dir / "library" / "anima_utils.py"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("")
    monkeypatch.setattr(plan_module, "CONSTRAINTS_FILE", tmp_path / "missing.txt")

    assert plan_install(paths, request).problems == ()


def test_reading_a_missing_constraints_file_gives_nothing(tmp_path: Path) -> None:
    assert read_constraints(tmp_path / "missing.txt") == ""
