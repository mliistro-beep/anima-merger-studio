"""Every guide key written in the code of the window names a card (M4.10e1).

Some "?" are made only with data (a result, a detail of the Library or the History, a list of
findings), so the sweep of the pages in `tests/e2e/test_every_page.py` never sees them. Their
keys are read here from the code with `ast`: every string that looks like a key of a command or
a topic of the guide must be a card. A prefix such as "grid." and the names of the fields given
to `modes.register` are not keys, nor is a file name such as "grid.json". Keys built at run
time (f-strings) are not seen here.
"""

import ast
from pathlib import Path

import anima_merger
from anima_merger.guide import load_guide

UI = Path(anima_merger.__file__).parent / "ui"
FILE_ENDINGS = (".json", ".jsonl", ".csv", ".txt", ".lock", ".png", ".jpg", ".safetensors")


def _register_names(tree: ast.AST) -> set[int]:
    """The ids of the names given to `modes.register`: they look like keys but name a field."""
    return {
        id(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "register"
        and node.args
    }


def _strings() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path in sorted(UI.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skipped = _register_names(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or id(node) in skipped:
                continue
            if isinstance(node.value, str):
                found.add((path.name, node.value))
    return found


def test_every_key_in_the_window_code_is_a_card() -> None:
    guide = load_guide("en")
    heads = set(guide.commands())

    keys = {
        (name, text)
        for name, text in _strings()
        if " " not in text
        and text.partition(".")[0] in heads
        and text.partition(".")[2]
        and not text.endswith(FILE_ENDINGS)
    }
    missing = sorted((name, key) for name, key in keys if key not in guide.cards)

    assert len(keys) > 100
    assert not missing
