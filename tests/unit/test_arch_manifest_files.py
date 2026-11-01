"""The manifests as data files: packaged, validated at load, loaded without slowing inspect."""

import json
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from fnmatch import fnmatchcase
from importlib import resources
from pathlib import Path

import pytest

from anima_merger.core.arch import ArchitectureError, InvalidManifest, ManifestError, manifest_files
from anima_merger.core.arch.manifest_files import MANIFEST_PACKAGE, load_step, parse_manifest

FILES = ("anima_28_to_40.json", "anima_40_to_52.json")
INSERTIONS_28_40 = {
    "2": 1, "5": 3, "8": 5, "11": 7, "14": 9, "17": 11,
    "21": 14, "24": 16, "27": 18, "30": 20, "33": 22, "36": 24,
}  # fmt: skip
INSERTIONS_40_52 = {
    "3": 2, "7": 5, "11": 8, "15": 11, "19": 14, "23": 17,
    "27": 20, "31": 23, "35": 26, "39": 29, "43": 32, "47": 35,
}  # fmt: skip


def raw(name: str) -> dict[str, object]:
    text = resources.files(MANIFEST_PACKAGE).joinpath("manifests", name).read_text("utf-8")
    data = json.loads(text)
    assert isinstance(data, dict)
    return data


@pytest.mark.parametrize("name", FILES)
def test_the_data_files_are_packaged_and_found_through_importlib_resources(name: str) -> None:
    assert resources.files(MANIFEST_PACKAGE).joinpath("manifests", name).is_file()


def test_the_data_files_have_the_agreed_content_and_nothing_else() -> None:
    first, second = raw(FILES[0]), raw(FILES[1])
    assert set(first) == set(second) == {"old_blocks", "new_blocks", "insertions", "source"}
    assert (first["old_blocks"], first["new_blocks"]) == (28, 40)
    assert (second["old_blocks"], second["new_blocks"]) == (40, 52)
    assert first["insertions"] == INSERTIONS_28_40
    assert second["insertions"] == INSERTIONS_40_52
    assert "Gazingstars123/Anima-2.9B" in str(first["source"])
    assert "lylogummy/Anima-3.8B" in str(second["source"])


GOOD = {"old_blocks": 4, "new_blocks": 6, "insertions": {"1": 0, "4": 2}, "source": "test"}


def test_a_valid_file_becomes_a_manifest() -> None:
    manifest = parse_manifest(GOOD, "t.json")
    assert (manifest.old_blocks, manifest.new_blocks) == (4, 6)
    assert manifest.inserted_blocks == (1, 4)
    assert manifest.source_of(4) == 2


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"old_blocks": 0}, "old_blocks"),
        ({"old_blocks": -4}, "old_blocks"),
        ({"new_blocks": 0}, "new_blocks"),
        ({"new_blocks": 7}, "old_blocks plus the number of insertions"),
        ({"insertions": {"1": 0}}, "old_blocks plus the number of insertions"),
        ({"insertions": {"1": 0, "6": 2}}, "inside the new range"),
        ({"insertions": {"-1": 0, "4": 2}}, "inside the new range"),
        ({"insertions": {"1": 4, "4": 2}}, "inside the old range"),
        ({"insertions": {"1": -1, "4": 2}}, "inside the old range"),
        ({"source": ""}, "source"),
        ({"source": 5}, "source"),
        ({"extra": 1}, "extra"),
        ({"insertions": {"a": 0, "4": 2}}, "insertions"),
    ],
)
def test_an_invalid_file_is_refused_with_a_clear_message(
    change: dict[str, object], fragment: str
) -> None:
    with pytest.raises(InvalidManifest) as caught:
        parse_manifest({**GOOD, **change}, "t.json")
    text = str(caught.value)
    assert "t.json" in text and fragment in text
    assert "Reinstall" in text
    assert isinstance(caught.value, ManifestError) and isinstance(caught.value, ArchitectureError)


def test_a_missing_field_is_refused() -> None:
    data = {k: v for k, v in GOOD.items() if k != "source"}
    with pytest.raises(InvalidManifest, match="source"):
        parse_manifest(data, "t.json")


def test_a_file_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(InvalidManifest, match="JSON object"):
        parse_manifest([1, 2], "t.json")


def test_importing_the_cli_and_the_arch_package_does_not_import_pydantic() -> None:
    code = (
        "import sys, anima_merger.cli, anima_merger.core.arch as a;"
        "a.manifest_between(28, 52);"
        "print('pydantic' in sys.modules)"
    )
    before = "import sys, anima_merger.cli, anima_merger.core.arch;print('pydantic' in sys.modules)"
    done = subprocess.run(
        [sys.executable, "-I", "-c", before], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "False"
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "True"  # loaded only when a manifest is asked for


FAKE_PACKAGE = "fake_manifest_package_for_tests"


@pytest.fixture
def fake_manifests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty `manifests` folder in a throw-away package that the loader reads instead."""
    folder = tmp_path / FAKE_PACKAGE / "manifests"
    folder.mkdir(parents=True)
    (tmp_path / FAKE_PACKAGE / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(manifest_files, "MANIFEST_PACKAGE", FAKE_PACKAGE)
    try:
        yield folder
    finally:
        sys.modules.pop(FAKE_PACKAGE, None)


NAME_28_40 = "anima_28_to_40.json"


def test_a_data_file_in_the_throw_away_package_loads_when_it_is_right(
    fake_manifests: Path,
) -> None:
    (fake_manifests / "anima_4_to_6.json").write_text(json.dumps(GOOD), encoding="utf-8")
    assert load_step(4, 6).inserted_blocks == (1, 4)


@pytest.mark.parametrize(
    "content",
    [b"{not json", b"\xff\xfe\x00 bad utf-8", b""],
    ids=["bad-json", "bad-utf8", "empty"],
)
def test_a_damaged_data_file_is_refused_with_advice(fake_manifests: Path, content: bytes) -> None:
    (fake_manifests / NAME_28_40).write_bytes(content)
    with pytest.raises(InvalidManifest) as caught:
        load_step(28, 40)
    assert NAME_28_40 in str(caught.value)
    assert "cannot be read" in str(caught.value) and "Reinstall" in str(caught.value)


def test_a_data_file_that_cannot_be_opened_is_refused_with_advice(fake_manifests: Path) -> None:
    (fake_manifests / NAME_28_40).mkdir()  # a folder where the file should be: read fails
    with pytest.raises(InvalidManifest, match="cannot be read"):
        load_step(28, 40)


def test_a_missing_data_file_is_refused_with_advice(fake_manifests: Path) -> None:
    with pytest.raises(InvalidManifest, match="cannot be read.*Reinstall"):
        load_step(28, 40)


def test_a_file_whose_name_does_not_match_its_content_is_refused(fake_manifests: Path) -> None:
    (fake_manifests / NAME_28_40).write_text(json.dumps(GOOD), encoding="utf-8")
    with pytest.raises(InvalidManifest) as caught:
        load_step(28, 40)
    text = str(caught.value)
    assert NAME_28_40 in text and "4 to 6" in text and "28 to 40" in text
    assert "Reinstall" in text


def test_the_file_path_refuses_what_the_shape_allows_but_the_rules_do_not() -> None:
    # a boolean is a number for Python, but not a block count
    with pytest.raises(InvalidManifest, match="old_blocks"):
        parse_manifest({**GOOD, "old_blocks": True}, "t.json")


ROOT = Path(__file__).resolve().parents[2]


def test_the_manifest_files_are_listed_in_the_package_data_of_pyproject() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["anima_merger"]
    assert "core/arch/manifests/*.json" in patterns
    package = ROOT / "src" / "anima_merger"
    files = sorted((package / "core" / "arch" / "manifests").glob("*.json"))
    assert {f.name for f in files} >= set(FILES)
    for file in files:
        relative = file.relative_to(package).as_posix()
        assert any(fnmatchcase(relative, pattern) for pattern in patterns), (
            f"{relative} is not covered by the package-data of pyproject.toml"
        )
