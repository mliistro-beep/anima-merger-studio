"""Every library the app and its runtime use is named in THIRD_PARTY_NOTICES.md (M5r8a)."""

import re
import tomllib
from pathlib import Path

import pytest

import anima_merger
from anima_merger.bootstrap.plan import EXTRA_PACKAGES, SD_SCRIPTS_COMMIT

ROOT = Path(anima_merger.__file__).resolve().parents[2]
NOTICES = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")


def _name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9_.\-]+", requirement)
    assert match is not None
    return match.group()


def _app_dependencies() -> list[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return [_name(item) for item in data["project"]["dependencies"]]


@pytest.mark.parametrize("name", [*_app_dependencies(), *(_name(i) for i in EXTRA_PACKAGES)])
def test_every_installed_dependency_is_named(name: str) -> None:
    assert re.search(rf"\b{re.escape(name)}\b", NOTICES, re.IGNORECASE), name


def test_the_pinned_commit_of_sd_scripts_is_the_one_installed() -> None:
    assert SD_SCRIPTS_COMMIT in NOTICES


@pytest.mark.parametrize(
    "name",
    [
        "ComfyUI",
        "Anima LoRA Studio",
        "CircleStone Labs Non-Commercial License",
        "NVIDIA Open Model License",
        "Qwen3",
        "Qwen-Image",
        "Civitai",
        "Kneedle",
    ],
)
def test_the_works_of_others_are_credited(name: str) -> None:
    assert name in NOTICES
