"""The guard of the interface texts: what the code marks for translation and what the catalogues
hold must agree, and the files already converted must not show a raw literal in the window.

The code is read with `ast` (nothing is imported), so the check also sees texts on paths no test
runs. Every scanned file is held to it: no raw literal reaches a Qt text call and no module
constant with words is left outside `N_`.
"""

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

import anima_merger
from anima_merger.i18n import SOURCE_LANGUAGE
from anima_merger.i18n.catalogue import read_catalogue
from anima_merger.i18n.model import Catalogue, placeholders, texts_root
from anima_merger.i18n.plurals import PLURAL_RULES
from anima_merger.runtime.language import LANGUAGES, Language

ROOT = Path(anima_merger.__file__).parent
SCANNED_FOLDERS = ("ui", "viewmodel", "jobs", "library", "history")
SCANNED_FILES = (
    "runtime/settings_edit.py",
    "runtime/settings.py",
    "runtime/recent_files.py",
    "runtime/private_json.py",
    "runtime/weight_presets.py",
    "runtime/data_dir.py",
    "runtime/data_dir_access.py",
    "core/messages.py",
    # why the previews refuse a checkpoint (the CLI and the Preview page)
    "preview/connector.py",
    # the notes on the settings read back from a picture (shown by the History and the Preview)
    "preview/png_settings_model.py",
    "preview/png_settings.py",
    "preview/png_parameters.py",
    # the heat maps of the Analysis page (the map of `compat` is translated with its page, M4.6b)
    "heatmap/view.py",
    "heatmap/build_common.py",
    "heatmap/build_checkpoint.py",
    "heatmap/build_lora.py",
    "heatmap/build_compare.py",
    "heatmap/build_compat.py",
    "heatmap/build_epochs.py",
)
TRANSLATED_LANGUAGES = tuple(language for language in LANGUAGES if language != SOURCE_LANGUAGE)

# The positions of the arguments the user reads, by the name of the call. A qualified name
# (`QMessageBox.question`) is for a static call.
_FIRST = (0,)
TEXT_ARGUMENTS: dict[str, tuple[int, ...]] = {
    **{
        name: _FIRST
        for name in (
            "setText",
            "setToolTip",
            "setWindowTitle",
            "setPlaceholderText",
            "setAccessibleName",
            "setSpecialValueText",
            "setHorizontalHeaderLabels",
            "setLabelText",
            "setFormat",
            "setTitle",
            "addItem",
            "addItems",
            "QLabel",
            "QPushButton",
            "QCheckBox",
            "QGroupBox",
            "QRadioButton",
            "QTableWidgetItem",
            "plain_label",
            "LogView",
        )
    },
    "addTab": (1,),
    # What the user reads in a problem, an error and a job: not the field id of a `FormProblem`.
    "FormProblem": (1,),
    "InvalidMergeForm": (0,),
    "InvalidBakeForm": (0,),
    "InvalidConvertForm": (0,),
    "InvalidLoraResizeForm": (0,),
    "InvalidLoraExtractForm": (0,),
    "NothingToMap": (0,),
    "InvalidHeatmapData": (0,),
    "AnalysisRefused": (0,),
    "InvalidRankValue": (0,),
    "ModelPathError": (0,),
    "WeightsFileError": (0,),
    "JobSpec": (0,),
    "PathPicker": (0, 2),
    **{
        f"QMessageBox.{name}": (1, 2)
        for name in ("question", "information", "warning", "critical", "about")
    },
    "QFileDialog.getExistingDirectory": (1,),
    "QFileDialog.getOpenFileName": (1, 3),
    "QFileDialog.getOpenFileNames": (1, 3),
    "QFileDialog.getSaveFileName": (1, 3),
}
TEXT_KEYWORDS = frozenset(
    {
        "text",
        "title",
        "caption",
        "filter",
        "label",
        "message",
        "placeholder",
        "toolTip",
        "windowTitle",
    }
)
MARKERS = frozenset({"t", "tn", "N_"})
# Calls that take the problem and the advice as `N_` texts and fill them with their keywords.
MESSAGE_CALLS = frozenset({"message_t"})
# Module constants with words that are not texts of the window (names, styles, keys).
CONSTANT_ALLOWLIST = frozenset(
    {
        ("ui/main_window.py", "APP_NAME"),  # the name of the app, the same in every language
        ("library/picture_facts.py", "MERGER_NAME"),  # a program name, kept in the index
        ("library/picture_facts.py", "STUDIO_NAME"),  # a program name, kept in the index
        ("library/civitai_client.py", "_USER_AGENT"),  # the app's name and version
        ("library/civitai_client.py", "_IMAGE_TYPES"),  # an HTTP Accept header, not a text
        ("library/civitai_parse.py", "ANIMA_BASE"),  # the name Civitai uses, compared as it is
        # the words A1111 / Forge write in the `parameters` of a picture, read as they are
        ("preview/png_parameters.py", "_NEGATIVE"),
        ("preview/png_parameters.py", "_PAIR"),
        ("ui/settings_page.py", "_ERROR_STYLE"),  # a style sheet
        ("ui/settings_page.py", "_LANGUAGE_NAMES"),  # each language in its own name
        ("viewmodel/bake_result.py", "_TE_SAVED"),  # reads a line of the command (English)
        ("viewmodel/lora_extract_result.py", "_ENERGY_LINE"),  # reads a line of the command
        ("viewmodel/merge_result.py", "_WRITTEN"),  # reads a line of the command (English)
        ("viewmodel/job_reason.py", "_ERROR_PREFIX"),  # reads a line of the command
        ("viewmodel/runtime_state.py", "SETUP_COMMAND"),  # a command, the same in every language
        ("ui/widgets/styles.py", "ERROR_STYLE"),  # a style sheet
        ("ui/widgets/styles.py", "WARNING_STYLE"),  # a style sheet
        ("ui/widgets/styles.py", "STRESSED_BUTTON_STYLE"),  # a style sheet
        ("ui/widgets/page_buttons.py", "_STYLE"),  # a style sheet
    }
)
# `t(problem)` and `t(advice)` in `message_t`: its parameters are the `N_` texts of its callers
# (the guard checks those callers: see test_the_texts_given_to_a_message_are_marked_and_filled).
PASS_THROUGH = frozenset(
    {
        ("core/messages.py", "problem"),
        ("core/messages.py", "advice"),
        # the labels of the filter choices: the N_ tables of viewmodel/library_table.py
        ("ui/library_filters.py", "label"),
        # the labels of the outcome filter: OUTCOME_CHOICES of viewmodel/history_table.py
        ("ui/history_filters.py", "label"),
    }
)
# `t(x.title)`, `t(x.summary)` and `t(x.group)`: the `PageSpec` fields, which hold `N_` texts
# (pages.py).
ATTRIBUTE_ALLOWLIST = frozenset({"title", "summary", "group"})


def source_files() -> list[Path]:
    found = [path for folder in SCANNED_FOLDERS for path in (ROOT / folder).rglob("*.py")]
    found.extend(ROOT / name for name in SCANNED_FILES)
    return sorted(found)


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def qualified_name(call: ast.Call) -> str | None:
    """`QMessageBox.question` for a static call, else the plain name."""
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        qualified = f"{func.value.id}.{func.attr}"
        if qualified in TEXT_ARGUMENTS:
            return qualified
    return call_name(call)


def calls(tree: ast.AST) -> Iterator[ast.Call]:
    return (node for node in ast.walk(tree) if isinstance(node, ast.Call))


def string_of(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


@dataclass(frozen=True)
class Marked:
    where: str
    name: str  # t, tn or N_
    source: str | None
    plural: str | None
    keywords: frozenset[str]
    splat: bool  # called with **values: the keywords cannot be known


def marked_calls() -> list[Marked]:
    found = []
    for path in source_files():
        for call in calls(parse(path)):
            name = call_name(call)
            if name not in MARKERS or not isinstance(call.func, ast.Name) or not call.args:
                continue
            plural = string_of(call.args[1]) if name == "tn" and len(call.args) > 1 else None
            found.append(
                Marked(
                    f"{relative(path)}:{call.lineno}",
                    name,
                    string_of(call.args[0]),
                    plural,
                    frozenset(k.arg for k in call.keywords if k.arg is not None),
                    any(k.arg is None for k in call.keywords),
                )
            )
    return found


def catalogue_of(language: Language) -> Catalogue:
    return read_catalogue(texts_root(), language, PLURAL_RULES[language].forms)


# -- how the code marks texts ----------------------------------------------------------------


def test_the_scan_finds_the_marked_texts() -> None:
    names = {marked.name for marked in marked_calls()}

    assert {"t", "N_"} <= names


def is_marked_constant(value: ast.expr | None) -> bool:
    """A module-level value made of `N_` texts: an `N_` call, or a dict/tuple/list whose strings
    are all inside `N_` (an empty string, a number or a key is not a text)."""
    if value is None:
        return False
    if isinstance(value, ast.Call):
        return isinstance(value.func, ast.Name) and value.func.id == "N_"
    return not any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value != ""
        and not inside_marker(value, node)
        and not is_dict_key(value, node)
        for node in ast.walk(value)
    )


def inside_marker(root: ast.expr, target: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "N_"
        and any(target is inner for inner in ast.walk(node))
        for node in ast.walk(root)
    )


def is_dict_key(root: ast.expr, target: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Dict) and any(target is key for key in node.keys)
        for node in ast.walk(root)
    )


def module_assignments(tree: ast.Module) -> dict[str, ast.expr | None]:
    found: dict[str, ast.expr | None] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found[node.target.id] = node.value
    return found


def reference_problem(first: ast.expr, assignments: dict[str, ast.expr | None]) -> str | None:
    """Why `first` (not a literal) is not a safe argument of `t`, or None when it is one: a name
    must be a module-level `N_` text, a subscript a module-level table of `N_` texts."""
    if isinstance(first, ast.Name):
        if is_marked_constant(assignments.get(first.id)) and first.id in assignments:
            return None
        return f"{first.id} is not a module-level N_ constant"
    if isinstance(first, ast.Subscript) and isinstance(first.value, ast.Name):
        table = first.value.id
        if table in assignments and is_marked_constant(assignments[table]):
            return None
        return f"{table} is not a module-level table of N_ texts"
    if isinstance(first, ast.Attribute) and first.attr in ATTRIBUTE_ALLOWLIST:
        return None
    return "it is not a literal or an N_ constant"


def test_the_source_of_a_marker_is_a_plain_literal() -> None:
    """`N_` and `tn` take literals; `t` takes a literal or a module-level `N_` constant, never a
    built text (f-string, concatenation, format call): word order differs in Italian."""
    problems = []
    for path in source_files():
        tree = parse(path)
        assignments = module_assignments(tree)
        for call in calls(tree):
            name = call_name(call)
            if name not in MARKERS or not isinstance(call.func, ast.Name) or not call.args:
                continue
            first = call.args[0]
            where = f"{relative(path)}:{call.lineno}: {name}()"
            passes_through = (
                isinstance(first, ast.Name) and (relative(path), first.id) in PASS_THROUGH
            )
            if string_of(first) is None and not passes_through:
                reason = (
                    reference_problem(first, assignments) if name == "t" else "it needs a literal"
                )
                if reason is not None:
                    problems.append(f"{where} {reason}")
            if name == "tn" and (len(call.args) < 2 or string_of(call.args[1]) is None):
                problems.append(f"{where} needs both forms literal")
    assert problems == []


def test_a_constant_that_forgot_n_is_found() -> None:
    tree = ast.parse("TEXT = 'Some words'\nOK = N_('Some words')\nT = {'k': N_('a b'), 'e': ''}\n")
    assignments = module_assignments(tree)

    assert reference_problem(ast.parse("TEXT", mode="eval").body, assignments) is not None
    assert reference_problem(ast.parse("OK", mode="eval").body, assignments) is None
    assert reference_problem(ast.parse("T[x]", mode="eval").body, assignments) is None
    assert reference_problem(ast.parse("missing", mode="eval").body, assignments) is not None
    assert reference_problem(ast.parse("a.b", mode="eval").body, assignments) is not None


def marked_text_of(argument: ast.expr, tree: ast.Module, line: int) -> str | None:
    """The English text an argument of `message_t` stands for: an inline `N_("...")`, or a name
    given an `N_("...")` text (the last assignment above the call)."""
    if isinstance(argument, ast.Name):
        found = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and node.lineno < line
            and any(isinstance(t, ast.Name) and t.id == argument.id for t in node.targets)
        ]
        if not found:
            return None
        argument = max(found, key=lambda node: node.lineno).value
    if isinstance(argument, ast.Call) and argument.args:
        return string_of(argument.args[0])
    return None


def test_the_texts_given_to_a_message_are_marked_and_filled() -> None:
    problems = []
    for path in source_files():
        tree = parse(path)
        for call in calls(tree):
            if call_name(call) not in MESSAGE_CALLS or len(call.args) < 3:
                continue
            names: set[str] = set()
            for argument in call.args[1:3]:
                text = marked_text_of(argument, tree, call.lineno)
                if text is None:
                    problems.append(f"{relative(path)}:{call.lineno}: an argument is not N_ text")
                else:
                    names |= placeholders(text)
            given = {k.arg for k in call.keywords if k.arg is not None}
            if names != given:
                problems.append(f"{relative(path)}:{call.lineno}: {sorted(names)} vs {given}")
    assert problems == []


def test_the_values_passed_are_the_placeholders_of_the_source() -> None:
    problems = []
    for marked in marked_calls():
        if marked.source is None or marked.splat or marked.name == "N_":
            continue
        names = placeholders(marked.source)
        given = marked.keywords | ({"count"} if marked.name == "tn" else set())
        if names != given:
            problems.append(f"{marked.where}: {marked.source!r} has {sorted(names)}, got {given}")
    assert problems == []


# -- the catalogues --------------------------------------------------------------------------


def expected_texts() -> set[str]:
    return {m.source for m in marked_calls() if m.name in {"t", "N_"} and m.source is not None}


def expected_plurals() -> set[tuple[str, str]]:
    return {
        (m.source, m.plural)
        for m in marked_calls()
        if m.name == "tn" and m.source is not None and m.plural is not None
    }


@pytest.mark.parametrize("language", TRANSLATED_LANGUAGES)
def test_every_marked_text_has_an_entry(language: Language) -> None:
    catalogue = catalogue_of(language)

    missing = sorted(expected_texts() - set(catalogue.texts))
    missing_plurals = sorted(
        (singular, plural)
        for singular, plural in expected_plurals()
        if singular not in catalogue.plurals or catalogue.plurals[singular].plural != plural
    )

    assert missing == []
    assert missing_plurals == []


@pytest.mark.parametrize("language", TRANSLATED_LANGUAGES)
def test_no_entry_is_left_without_a_text_in_the_code(language: Language) -> None:
    catalogue = catalogue_of(language)

    assert sorted(set(catalogue.texts) - expected_texts()) == []
    assert sorted(set(catalogue.plurals) - {singular for singular, _ in expected_plurals()}) == []


@pytest.mark.parametrize("language", TRANSLATED_LANGUAGES)
def test_the_placeholders_of_a_translation_are_those_of_its_source(language: Language) -> None:
    catalogue = catalogue_of(language)

    different = [
        source
        for source, text in catalogue.texts.items()
        if placeholders(source) != placeholders(text)
    ]

    assert different == []  # the loader refuses it too; the guard says it with the text


@pytest.mark.parametrize("language", TRANSLATED_LANGUAGES)
def test_italian_texts_have_accents_where_italian_needs_them(language: Language) -> None:
    ascii_forms = ("perche ", "piu ", "gia ", "cosi ", "puo ", " e' ", "pero ", "verra ")
    texts = [*catalogue_of(language).texts.values()]
    for entry in catalogue_of(language).plurals.values():
        texts.extend(entry.forms)

    # whole words only: "energia " ends with "gia " and is right
    words = [re.compile(rf"(?<![^\W\d_]){re.escape(word.strip())}(?=\s|$)") for word in ascii_forms]
    found = [text for text in texts for word in words if word.search(text.lower())]

    assert found == []


# -- raw literals in the scanned files -----------------------------------------------------


def is_raw_text(node: ast.expr) -> bool:
    """A literal (or built text) with words in it: what the user would read untranslated."""
    if isinstance(node, ast.JoinedStr):
        return True
    text = string_of(node)
    if text is not None:
        return any(char.isalpha() for char in re.sub(r"%[a-z]", "", text))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return is_raw_text(node.left) or is_raw_text(node.right)
    if isinstance(node, ast.List | ast.Tuple):
        return any(is_raw_text(item) for item in node.elts)
    return False


def raw_text_calls(path: Path) -> list[str]:
    found = []
    for call in calls(parse(path)):
        name = qualified_name(call)
        if name not in TEXT_ARGUMENTS:
            continue
        positional = any(
            i < len(call.args) and is_raw_text(call.args[i]) for i in TEXT_ARGUMENTS[name]
        )
        keyword = any(k.arg in TEXT_KEYWORDS and is_raw_text(k.value) for k in call.keywords)
        if positional or keyword:
            found.append(f"{relative(path)}:{call.lineno}: {name}(...)")
    return found


def is_capitalised_word(text: str) -> bool:
    """`Merge`, `Ready`: one word as a label is written (not `KB`, not `MAX_LINES`)."""
    return len(text) > 2 and text.isalpha() and text[0].isupper() and text[1:].islower()


def is_word_constant(node: ast.expr | None) -> bool:
    return node is not None and (
        isinstance(node, ast.JoinedStr)
        or (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and any(char.isalpha() for char in node.value)
            and (" " in node.value.strip() or is_capitalised_word(node.value))
        )
    )


def raw_constants(path: Path) -> list[str]:
    """Module constants with words in them that are not wrapped in `N_` (the allowlist holds the
    ones that are not texts of the window)."""
    found = []
    for name, value in module_assignments(parse(path)).items():
        if value is None or (relative(path), name) in CONSTANT_ALLOWLIST:
            continue
        holds_words = any(
            is_word_constant(node)
            and not inside_marker(value, node)
            and not is_dict_key(value, node)
            for node in ast.walk(value)
            if isinstance(node, ast.expr)
        )
        if holds_words:
            found.append(f"{relative(path)}: {name}")
    return found


def test_no_file_passes_a_raw_literal_to_a_text_setter() -> None:
    problems = []
    for path in source_files():
        problems.extend(raw_text_calls(path))
    assert problems == []


def test_no_file_holds_an_unmarked_text_constant() -> None:
    problems = []
    for path in source_files():
        problems.extend(raw_constants(path))
    assert problems == []


def test_the_raw_checks_see_what_they_should() -> None:
    source = (
        "TEXT = 'Some words here'\nOK = N_('Some words here')\n"
        "QMessageBox.question(self, 'Title', 'Body text')\n"
        "QFileDialog.getOpenFileName(self, 'Open it', start, 'Models (*.safetensors)')\n"
        "tabs.addTab(page, 'Merge')\nbox.setLabelText('Wait now')\nQPushButton(text='Go')\n"
        "bar.setFormat('%p%')\nQMessageBox.question(self, APP, t('x'))\n"
    )
    folder = ROOT / "ui"
    probe = folder.parent / "_probe_for_the_guard.py"
    probe.write_text(source, encoding="utf-8")
    try:
        constants = raw_constants(probe)
        found = raw_text_calls(probe)
    finally:
        probe.unlink()

    assert constants == ["_probe_for_the_guard.py: TEXT"]
    assert [line.split(": ")[1] for line in found] == [
        "QMessageBox.question(...)",
        "QFileDialog.getOpenFileName(...)",
        "addTab(...)",
        "setLabelText(...)",
        "QPushButton(...)",
    ]


def test_a_raw_literal_in_a_problem_or_an_error_is_flagged_and_a_wrapped_one_is_not() -> None:
    source = (
        "FormProblem('out', 'Choose a file now')\n"
        "FormProblem('out', t('Choose a file now'))\n"
        "FormProblem(field='out', text='Choose a file now')\n"
        "InvalidMergeForm('Not a number here', 'seed')\n"
        "InvalidBakeForm(f'LoRA {n} has no file')\n"
        "InvalidConvertForm(t('There is no file'), 'file')\n"
        "ModelPathError('The path is empty')\n"
        "WeightsFileError(t('Cannot read it'))\n"
        "JobSpec('Merge into x', args)\n"
        "JobSpec(label=t('Merge into {name}', name=n), args=args)\n"
        "FormProblem('some-field-id', t('x y'))\n"
    )
    probe = ROOT / "ui" / "_probe_for_the_problem_guard.py"
    probe.write_text(source, encoding="utf-8")
    try:
        found = raw_text_calls(probe)
    finally:
        probe.unlink()

    assert [line.split(": ")[0].rsplit(":", 1)[1] for line in found] == [
        "1",
        "3",
        "4",
        "5",
        "7",
        "9",
    ]


def test_the_seed_button_of_the_preview_is_not_named_after_the_weights_of_the_merge() -> None:
    texts = catalogue_of("it").texts

    assert texts["Random seed"] == "Seed casuale"
    assert texts["Seed of random weights"] == "Seme dei pesi casuali"
