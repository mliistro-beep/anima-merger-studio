"""A leading `~` in a typed path is the home folder, as in a shell; nothing else changes."""

from pathlib import Path

import pytest

from anima_merger.viewmodel.path_text import expand_home


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_a_leading_tilde_is_the_home_folder(home: Path) -> None:
    assert expand_home("~/out/a.safetensors") == f"{home}/out/a.safetensors"
    assert expand_home("  ~/out/a.safetensors ") == f"{home}/out/a.safetensors"
    assert expand_home("~") == str(home) and expand_home("~/") == f"{home}/"


@pytest.mark.parametrize(
    "text",
    ["", "  ", "/abs/a.safetensors", "rel/a.safetensors", "~other/a", "a/~/b", "~~/a", "x~/a"],
)
def test_any_other_text_is_left_as_it_is(home: Path, text: str) -> None:
    assert expand_home(text) == text
