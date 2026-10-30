import tomllib
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import anima_merger

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    declared = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]
    assert anima_merger.__version__ == declared


def test_version_matches_installed_metadata() -> None:
    assert anima_merger.__version__ == version("anima-merger")


def test_package_ships_type_marker() -> None:
    assert files("anima_merger").joinpath("py.typed").is_file()
