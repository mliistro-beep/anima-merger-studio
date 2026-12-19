"""`anima-merger license`: version, license, the notice and the credits (M5r8a)."""

from pathlib import Path

import pytest

import anima_merger
from anima_merger.cli import main


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_license_shows_version_author_notice_and_credits(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["license"]) == 0

    out = capsys.readouterr().out
    assert anima_merger.__version__ in out and "Mauro Liistro" in out
    assert "GPL-3.0-or-later" in out and "WITHOUT ANY WARRANTY" in out
    assert "Before you start" in out and "Third-party notices" in out
    assert "TERMS AND CONDITIONS" not in out  # the full GPL only with --full


def test_license_full_adds_the_text_of_the_gpl(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["license", "--full"]) == 0
    assert "TERMS AND CONDITIONS" in capsys.readouterr().out


def test_license_follows_an_italian_system(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANG", "it_IT.UTF-8")
    assert main(["license"]) == 0
    assert "Prima di cominciare" in capsys.readouterr().out


def test_license_never_asks_nor_records_acceptance(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from anima_merger.about.notice import notice_accepted
    from anima_merger.runtime.data_dir import settings_file

    main(["license"])

    import os
    import sys

    assert not notice_accepted(settings_file(sys.platform, os.environ, home))
