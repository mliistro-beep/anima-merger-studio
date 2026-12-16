"""The images of Civitai in the terminal: downloaded by `library civitai`, chosen with
`library civitai-images`, listed by `library show`, deleted when no longer wanted."""

from pathlib import Path

import pytest

from anima_merger import cli_library, cli_library_images
from tests.unit.civitai_helpers import model_answer, version_answer
from tests.unit.test_cli_library import home, run
from tests.unit.test_cli_library import ready as ready_library
from tests.unit.test_cli_library_civitai_command import acl
from tests.unit.test_library_civitai_images import short

__all__ = ["home"]  # the fixture, used by name

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
IMAGES = [
    {"url": "https://image.civitai.com/k/a/width=450/1.jpeg", "nsfwLevel": 1, "type": "image"},
    {"url": "https://image.civitai.com/k/b/width=450/2.jpeg", "nsfwLevel": 4, "type": "image"},
]


class Civitai:
    def __init__(self) -> None:
        self.digests: list[str] = []
        self.images: list[str] = []

    def answer(self, url: str) -> object | None:
        if "by-hash" in url:
            sha = url.rsplit("/", 1)[1]
            return version_answer(sha=sha, images=IMAGES)
        return model_answer()

    def image(self, url: str) -> bytes | None:
        self.images.append(url)
        return PNG


@pytest.fixture
def civitai(monkeypatch: pytest.MonkeyPatch) -> Civitai:
    fake = Civitai()
    monkeypatch.setattr(cli_library, "_fetch", fake.answer)
    monkeypatch.setattr(cli_library, "_pause", lambda: None)
    monkeypatch.setattr(cli_library_images, "_fetch_image", fake.image)
    monkeypatch.setattr(cli_library_images, "_pause", lambda: None)
    return fake


def ready(home: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    lib = ready_library(home, capsys)
    assert run(capsys, "civitai-site", "com")[0] == 0
    return lib


def images_root(home: Path) -> Path:
    return home / "share" / "anima-merger-studio" / "library" / "civitai-images"


def saved(home: Path) -> list[str]:
    root = images_root(home)
    if not root.exists():
        return []
    return sorted(short(p.name) for p in root.rglob("*") if p.is_file())


def test_a_search_downloads_the_images_up_to_pg13(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: Civitai
) -> None:
    lib = ready(home, capsys)

    code, out, _ = run(capsys, "civitai", acl(lib))

    assert code == 0 and "Civitai images: 1 downloaded" in out
    assert saved(home) == ["com-0.png"] and len(civitai.images) == 1
    shown = run(capsys, "show", acl(lib))[1]
    assert "Civitai image (PG):" in shown and "com-0-" in shown


def test_no_images_downloads_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: Civitai
) -> None:
    lib = ready(home, capsys)
    code, out, _ = run(capsys, "civitai", acl(lib), "--no-images")
    assert code == 0 and civitai.images == [] and saved(home) == []
    assert "Civitai images" not in out


def test_images_turned_off_in_the_settings_download_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: Civitai
) -> None:
    lib = ready(home, capsys)
    code, out, _ = run(capsys, "civitai-images", "off")
    assert code == 0 and "off" in out
    run(capsys, "civitai", acl(lib))
    assert civitai.images == [] and saved(home) == []


def test_the_state_says_the_limit(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "civitai-images")
    assert code == 0 and "on" in out and "PG-13" in out and "adult levels: locked" in out


def test_an_adult_limit_needs_adult(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: Civitai
) -> None:
    code, _, err = run(capsys, "civitai-images", "--limit", "R")
    assert code == 1 and "adult" in err
    code, out, _ = run(capsys, "civitai-images", "--limit", "R", "--adult")
    assert code == 0 and "up to R" in out and "adults only" in out


def test_locking_the_adult_levels_deletes_the_images_above_pg13(
    home: Path, capsys: pytest.CaptureFixture[str], civitai: Civitai
) -> None:
    lib = ready(home, capsys)
    run(capsys, "civitai-images", "--limit", "R", "--adult")
    run(capsys, "civitai", acl(lib))
    assert saved(home) == ["com-0.png", "com-1.png"]

    code, out, _ = run(capsys, "civitai-images", "--no-adult")

    assert code == 0 and "PG-13" in out and "1 image deleted" in out
    assert saved(home) == ["com-0.png"]


def test_the_real_image_fetch_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[object] = []

    def fetch(url: str, *, max_bytes: int) -> bytes:
        asked.append((url, max_bytes))
        return PNG

    monkeypatch.setattr(cli_library_images, "fetch_bytes", fetch)
    assert cli_library_images._fetch_image("https://image.civitai.com/x.png") == PNG
    assert asked == [("https://image.civitai.com/x.png", 10 * 1024 * 1024)]


def test_the_limits_of_the_parser_are_those_of_the_settings() -> None:
    from anima_merger.cli_library_parser import IMAGE_LIMIT_CHOICES
    from anima_merger.runtime.settings import IMAGE_LIMITS

    assert IMAGE_LIMIT_CHOICES == IMAGE_LIMITS
