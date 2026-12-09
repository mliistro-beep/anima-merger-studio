"""The cards of the safety findings: one per `Code`, of the kind and label the core gives it.

The level and the reliability of each code are read from the core itself (the `warning(...)` and
`error(...)` calls, parsed with `ast`), so a card cannot drift from what the checks say.
`PENDING_CODES` lists the codes whose cards are not written yet: M4.10b2 must empty it.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

import anima_merger
from anima_merger.core.safety_types import Code, Finding, Level, Reliability
from anima_merger.guide import UnknownGuideKey, available_languages, load_guide
from anima_merger.guide.findings import finding_card, finding_key, from_finding_reliability

CORE = Path(anima_merger.__file__).parent / "core"
PENDING_CODES = frozenset(
    code for code in Code if code.value.startswith(("compat_", "epochs_", "fix_"))
)
# Codes the core passes through a variable to `warning(code, text)` (certain): the parse below
# cannot follow them, so they are declared here; a test checks no direct call names them.
INDIRECT_CODES = {
    Code.FIX_COPIED_ONLY_FIXED: (Level.WARNING, Reliability.CERTAIN),
    Code.FIX_COPIED_TEXT_ENCODER: (Level.WARNING, Reliability.CERTAIN),
    Code.FIX_COPIED_OUTSIDE_BLOCKS: (Level.WARNING, Reliability.CERTAIN),
    Code.FIX_COPIED_NO_UPDATE: (Level.WARNING, Reliability.CERTAIN),
}
_FACTORIES = {"error": Level.ERROR, "warning": Level.WARNING, "text_findings": Level.WARNING}
# The only file that hands a code to a factory through a variable (the INDIRECT_CODES above and
# the `text_findings` helper).
VARIABLE_CODE_FILES = frozenset({"compat_fix_findings.py"})


def _member(node: ast.expr, owner: str) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.attr if node.value.id == owner else None
    return None


def _factory_name(call: ast.Call) -> str | None:
    """`warning(...)` and also `safety_types.warning(...)`."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def _code_argument(call: ast.Call) -> ast.expr | None:
    given = [keyword.value for keyword in call.keywords if keyword.arg == "code"]
    return given[0] if given else (call.args[0] if call.args else None)


def _factory_calls() -> Iterator[tuple[Path, ast.Call]]:
    for path in sorted(CORE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and _factory_name(node) in _FACTORIES:
                yield path, node


def _reliability(call: ast.Call) -> Reliability:
    given = [keyword.value for keyword in call.keywords if keyword.arg == "reliability"]
    if not given and len(call.args) == 3 and _factory_name(call) != "text_findings":
        given = [call.args[2]]
    if not given:
        return Reliability.CERTAIN
    name = _member(given[0], "Reliability")
    assert name is not None, f"line {call.lineno}: the reliability must be a Reliability member"
    return Reliability[name]


def _direct_uses() -> Iterator[tuple[Code, Level, Reliability]]:
    for _path, call in _factory_calls():
        argument = _code_argument(call)
        code = _member(argument, "Code") if argument is not None else None
        if code is not None:
            yield Code[code], _FACTORIES[str(_factory_name(call))], _reliability(call)


def _code_uses() -> dict[Code, set[tuple[Level, Reliability]]]:
    uses: dict[Code, set[tuple[Level, Reliability]]] = {}
    for code, level, reliability in _direct_uses():
        uses.setdefault(code, set()).add((level, reliability))
    return uses


USES = _code_uses()


def _spec(code: Code) -> tuple[Level, Reliability]:
    if code in INDIRECT_CODES:
        return INDIRECT_CODES[code]
    uses = USES[code]
    assert len(uses) == 1, f"{code} is used with several levels or labels: {uses}"
    return next(iter(uses))


def test_the_parse_finds_every_code_except_the_declared_indirect_ones() -> None:
    assert set(USES) == set(Code) - set(INDIRECT_CODES)


def test_only_the_declared_file_passes_a_code_through_a_variable() -> None:
    variable = set()
    for path, call in _factory_calls():
        argument = _code_argument(call)
        if argument is None or _member(argument, "Code") is None:
            variable.add(path.name)

    assert variable == VARIABLE_CODE_FILES


def test_findings_are_built_only_through_the_factories() -> None:
    built = set()
    for path in sorted(CORE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and _factory_name(node) == "Finding":
                built.add(path.name)

    assert built == {"safety_types.py"}


def test_the_indirect_codes_are_named_in_the_variable_file() -> None:
    text = (CORE / "compat_fix_findings.py").read_text(encoding="utf-8")
    for code in INDIRECT_CODES:
        assert f"Code.{code.name}" in text, code


def test_each_code_has_one_level_and_one_reliability() -> None:
    assert {code: uses for code, uses in USES.items() if len(uses) != 1} == {}


def test_finding_key_is_the_topic_the_level_and_the_code_with_hyphens() -> None:
    assert finding_key(Level.ERROR, Code.SHAPES_DIFFER) == "checks.error.shapes-differ"
    assert finding_key(Level.WARNING, Code.TURBO_LORA) == "checks.warning.turbo-lora"


def test_the_reliability_of_a_finding_maps_to_the_card_labels() -> None:
    assert [from_finding_reliability(item) for item in Reliability] == [
        "certo",
        "probabile",
        "da_verificare",
    ]


@pytest.mark.parametrize("language", available_languages())
def test_finding_card_returns_the_card_of_the_finding(language: str) -> None:
    guide = load_guide(language)
    finding = Finding(Level.WARNING, Code.TURBO, "text", Reliability.PROBABLE)

    card = finding_card(guide, finding)

    assert card.key == "checks.warning.turbo"
    assert card.kind == "warning"


@pytest.mark.parametrize("language", available_languages())
def test_finding_card_of_a_level_the_code_does_not_have_is_unknown(language: str) -> None:
    finding = Finding(Level.ERROR, Code.TURBO, "text", Reliability.PROBABLE)

    with pytest.raises(UnknownGuideKey):
        finding_card(load_guide(language), finding)


@pytest.mark.parametrize("language", available_languages())
def test_every_written_code_has_its_card_with_the_level_and_label_of_the_core(
    language: str,
) -> None:
    guide = load_guide(language)
    specs = {code: _spec(code) for code in Code if code not in PENDING_CODES}
    expected = {
        finding_key(level, code): from_finding_reliability(reliability)
        for code, (level, reliability) in specs.items()
    }

    found = {card.key: card.reliability for card in guide.cards_of("checks")}

    assert found == expected


@pytest.mark.parametrize("language", available_languages())
def test_the_kind_of_a_check_card_is_its_level(language: str) -> None:
    for card in load_guide(language).cards_of("checks"):
        assert card.kind == card.key.split(".")[1], card.key
