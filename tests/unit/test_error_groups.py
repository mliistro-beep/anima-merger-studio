"""Every error of the app falls into a group explained by one guide card, or is said to have
none (M4.10c)."""

import ast
import importlib
import pkgutil
from pathlib import Path

import pytest

import anima_merger
from anima_merger.core.arch.errors import CannotRemapDown, NotAnimaModel
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io_tensor_data import TensorNotFinite
from anima_merger.core.lora_delta_errors import InvalidLoraFactors, LoraGenerationMismatch
from anima_merger.core.precision import Fp8NotAllowed, UnsupportedSource
from anima_merger.guide import load_guide
from anima_merger.guide.error_groups import (
    GROUP_OF,
    GROUPS,
    NO_CARD,
    error_group,
    error_key,
    group_of,
)
from anima_merger.viewmodel.merge_form import InvalidMergeForm

_SKIPPED = (".__main__", ".main")
_NOT_IMPORTED = frozenset({"ui", "runtime_scripts"})  # Qt, and the runtime venv only


def _all_errors() -> set[type[AnimaMergerError]]:
    for module in pkgutil.walk_packages(anima_merger.__path__, "anima_merger."):
        name = module.name
        if name.endswith(_SKIPPED) or _NOT_IMPORTED & set(name.split(".")):
            continue
        importlib.import_module(name)
    found: set[type[AnimaMergerError]] = set()
    todo = [AnimaMergerError]
    while todo:
        for kind in todo.pop().__subclasses__():
            if kind not in found:
                found.add(kind)
                todo.append(kind)
    return found


def _name(kind: type) -> str:
    return f"{kind.__module__}.{kind.__qualname__}".removeprefix("anima_merger.")


def test_every_error_of_the_app_has_a_group_or_is_said_to_have_no_card() -> None:
    lost = [
        _name(kind)
        for kind in _all_errors()
        if group_of(kind) is None and not any(_name(base) in NO_CARD for base in kind.__mro__)
    ]
    assert sorted(lost) == []


@pytest.mark.parametrize("name", sorted({*GROUP_OF, *("anima_merger." + n for n in NO_CARD)}))
def test_every_class_named_is_a_real_error_of_the_app(name: str) -> None:
    module, _, cls = name.rpartition(".")
    kind = getattr(importlib.import_module(module), cls)
    assert issubclass(kind, AnimaMergerError)


def test_the_most_specific_class_named_gives_the_group() -> None:
    assert error_group(NotAnimaModel("x")) == "not-anima"
    assert error_group(CannotRemapDown("x")) == "models-differ"  # not remap, its parent
    assert error_group(LoraGenerationMismatch("x")) == "models-differ"
    assert error_group(InvalidLoraFactors("x")) == "lora-format"
    assert error_group(UnsupportedSource("x")) == "not-anima"
    assert error_group(Fp8NotAllowed("x")) == "precision"
    assert group_of(TensorNotFinite) == "file-damaged"


def test_a_form_error_or_an_error_of_another_kind_has_no_group() -> None:
    assert error_group(InvalidMergeForm("x")) is None
    assert error_group(ValueError("x")) is None
    assert error_group(OSError("x")) is None


@pytest.mark.parametrize("language", ["en", "it"])
def test_every_group_has_its_error_card_and_no_card_is_left_over(language: str) -> None:
    cards = {card.key: card for card in load_guide(language).cards_of("errors")}
    assert set(cards) == {error_key(group) for group in GROUPS}
    assert all(card.kind == "error" for card in cards.values())


def test_the_errors_of_the_modules_not_imported_above_are_named_too() -> None:
    root = Path(anima_merger.__file__).parent
    named = {*GROUP_OF, *("anima_merger." + n for n in NO_CARD)}
    for folder in _NOT_IMPORTED:
        for path in (root / folder).rglob("*.py"):
            module = ".".join(path.relative_to(root.parent).with_suffix("").parts)
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                bases = [ast.unparse(b) for b in getattr(node, "bases", ())]
                if isinstance(node, ast.ClassDef) and any(b.endswith("Error") for b in bases):
                    assert f"{module}.{node.name}" in named, (path, node.name)
