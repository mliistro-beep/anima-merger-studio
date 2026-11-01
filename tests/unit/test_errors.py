"""The common base of the expected failures of the app."""

import ast
from pathlib import Path

import pytest

from anima_merger.core.arch.errors import ArchitectureError
from anima_merger.core.blockmap.errors import BlockMapError
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect.scan import InspectPathError
from anima_merger.core.io import SafetensorsHeaderError
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_format.errors import LoraFormatError
from anima_merger.core.safe_write import SafeWriteError

ROOTS = (
    SafeWriteError,
    SafetensorsHeaderError,
    BlockMapError,
    ArchitectureError,
    InspectPathError,
    LoraFormatError,
)


@pytest.mark.parametrize("root", ROOTS, ids=lambda cls: cls.__name__)
def test_every_root_error_derives_from_the_common_base_and_value_error(
    root: type[Exception],
) -> None:
    assert issubclass(root, AnimaMergerError)
    assert issubclass(root, ValueError)


def test_the_base_is_a_value_error() -> None:
    assert issubclass(AnimaMergerError, ValueError)


def test_a_cancel_is_not_a_failure() -> None:
    assert not issubclass(Cancelled, AnimaMergerError)


def test_the_errors_module_imports_nothing_from_the_project() -> None:
    import anima_merger.core.errors as module

    tree = ast.parse(Path(module.__file__ or "").read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(("." * node.level) + (node.module or ""))
    assert [name for name in imported if name.startswith((".", "anima_merger"))] == []
