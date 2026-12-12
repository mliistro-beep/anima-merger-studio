"""`library civitai` and `library civitai-site`: off by default, sites chosen, answers kept."""

import json
import time
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_library
from anima_merger.cli import main
from tests.unit.civitai_helpers import model_answer, version_answer
from tests.unit.test_cli_library import home, index_path, ready, run

__all__ = ["home"]  # the fixture, used by name


class FakeCivitai:
    def __init__(self, answers: dict[str, object]) -> None:
        self.answers = answers
        self.asked: list[str] = []
        self.during: list[object] = []

    def __call__(self, url: str) -> object | None:
        self.asked.append(url)
        for action in self.during:
            action()  # type: ignore[operator]
        self.during.clear()
        return next((a for part, a in self.answers.items() if part in url), None)


@pytest.fixture
def civitai(monkeypatch: pytest.MonkeyPatch) -> FakeCivitai:
    fake = FakeCivitai({})
    monkeypatch.setattr(cli_library, "_fetch", fake)
    monkeypatch.setattr(cli_library, "_pause", lambda: None)
    return fake


def acl(lib: Path) -> str:
    return str(lib / "acl" / "acl.safetensors")


def saved(home: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(index_path(home).read_text(encoding="utf-8"))
    return data


def test_off_by_default_nothing_is_sent(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: FakeCivitai
) -> None:
    lib = ready(home, capsys)
    code, _, err = run(capsys, "civitai", acl(lib))
    assert code == 1 and "turned off" in err and civitai.asked == []


def test_the_site_choice_is_saved_and_shown(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert "off" in run(capsys, "civitai-site")[1]
    code, out, _ = run(capsys, "civitai-site", "red")
    assert code == 0 and "civitai.red only" in out
    assert "civitai.red only" in run(capsys, "civitai-site")[1]


def test_a_file_is_looked_up_kept_and_shown(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: FakeCivitai
) -> None:
    lib = ready(home, capsys)
    run(capsys, "civitai-site", "both")
    code, out, _ = run(capsys, "civitai", acl(lib))
    assert code == 0 and "0 found, 1 not found" in out
    assert "Not looked up" not in out and len(civitai.asked) == 2
    assert {item["site"] for item in saved(home)["civitai"]} == {"com", "red"}
    assert "not found on civitai.com, civitai.red" in run(capsys, "show", acl(lib))[1]


def test_a_found_file_shows_civitai_in_show(
    home: Path,
    capsys: pytest.CaptureFixture[str],
    civitai: FakeCivitai,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = ready(home, capsys)
    run(capsys, "civitai-site", "com")
    real = cli_library._hash
    digests: list[str] = []

    def hash_file(path: Path) -> str:
        digests.append(real(path))
        return digests[-1]

    monkeypatch.setattr(cli_library, "_hash", hash_file)

    def answer(url: str) -> object | None:
        civitai.asked.append(url)
        return version_answer(sha=digests[0]) if "by-hash" in url else model_answer()

    monkeypatch.setattr(cli_library, "_fetch", answer)
    code, out, _ = run(capsys, "civitai", acl(lib))
    assert code == 0 and "1 found" in out and "Not Artists Styles" in out
    shown = run(capsys, "show", acl(lib))[1]
    assert "Civitai (civitai.com" in shown and "obuyb404" in shown and digests[0] in shown


def test_all_files_and_a_site_for_once(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: FakeCivitai
) -> None:
    ready(home, capsys)
    run(capsys, "civitai-site", "both")
    code, out, _ = run(capsys, "civitai", "--all", "--site", "red")
    assert code == 0 and "0 found, 3 not found" in out
    assert len(civitai.asked) == 3 and all("civitai.red" in url for url in civitai.asked)
    run(capsys, "civitai", "--all", "--site", "red")
    assert len(civitai.asked) == 3  # kept: not asked again
    run(capsys, "civitai", "--all", "--site", "red", "--refresh")
    assert len(civitai.asked) == 6


@pytest.mark.parametrize("args", [(), ("x.safetensors", "--all")])
def test_a_file_or_all(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: FakeCivitai, args: tuple[str, ...]
) -> None:
    ready(home, capsys)
    run(capsys, "civitai-site", "com")
    code, _, err = run(capsys, "civitai", *args)
    assert code == 1 and "--all" in err and civitai.asked == []


def test_a_file_not_in_the_library(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: FakeCivitai
) -> None:
    ready(home, capsys)
    run(capsys, "civitai-site", "com")
    code, _, err = run(capsys, "civitai", str(home / "other.safetensors"))
    assert code == 1 and "not in the Library" in err and civitai.asked == []


def test_data_written_meanwhile_are_kept(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: FakeCivitai
) -> None:
    lib = ready(home, capsys)
    run(capsys, "civitai-site", "com")
    civitai.during.append(lambda: main(["library", "set", acl(lib), "--note", "kept"]))
    assert run(capsys, "civitai", acl(lib))[0] == 0
    runs = saved(home)["runs"]
    assert any(item["data"]["note"] == "kept" for item in runs)
    assert saved(home)["civitai"]


def test_the_real_fetch_and_pause_are_the_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[object] = []

    def fetch(url: str) -> object:
        asked.append(url)
        return {"id": 1}

    def sleep(seconds: float) -> None:
        asked.append(seconds)

    monkeypatch.setattr(cli_library, "fetch_json", fetch)
    monkeypatch.setattr(time, "sleep", sleep)
    assert cli_library._fetch("https://civitai.com/api/v1/models/1") == {"id": 1}
    cli_library._pause()
    assert asked == ["https://civitai.com/api/v1/models/1", cli_library.PAUSE_SECONDS]
    assert cli_library.PAUSE_SECONDS >= 1
