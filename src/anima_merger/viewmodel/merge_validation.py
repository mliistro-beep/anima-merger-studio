"""What the Merge page checks before it runs anything, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do. It reads the file system only to look (the files exist,
the output is a new `.safetensors` in an existing folder: `core.output_destination`, the same
check `merge --check` runs, so a refused output is told now and not after a long wait). The block
counts of the models come from the headers read by the model fields; a model whose count is not
known (still being read, or not usable) is a problem of its own. Warnings of the real check
(estimate, disk space) come from the `--check` job.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import short_text
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.output_destination import check_output_destination
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_presets import PRESETS
from anima_merger.viewmodel.merge_bounds import bounds_state
from anima_merger.viewmodel.merge_choices import method_label, models_range, role_text
from anima_merger.viewmodel.merge_form import (
    KEEP_PRECISION,
    NEW_BLOCKS_MODES,
    PRECISIONS,
    InvalidMergeForm,
    MergeForm,
    WeightsSource,
    parse_bound,
    parse_seed,
    weights_choice,
)
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path

_SLOT_FIELDS = ("model_a", "model_b", "model_c")


@dataclass(frozen=True)
class FormProblem:
    field: str  # `model_a`, `out`, `weights`...: what the message is about
    text: str


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _count_of(counts: Sequence[int | None], index: int) -> int | None:
    return counts[index] if index < len(counts) else None


def _model_problems(form: MergeForm, counts: Sequence[int | None]) -> list[FormProblem]:
    low, high = models_range(form.method)
    label = method_label(form.method)
    problems: list[FormProblem] = []
    for index, raw in enumerate((form.model_a, form.model_b, form.model_c)):
        text, field, role = raw.strip(), _SLOT_FIELDS[index], role_text(form.method, index)
        if not text:
            if index < low:
                problems.append(
                    FormProblem(field, f"Choose model {role}: {label} needs {low} models.")
                )
        elif index >= high:
            problems.append(
                FormProblem(
                    field,
                    f"Clear model {role}: {label} takes {high} models, so it would not be used. "
                    "Or choose a method that takes more models.",
                )
            )
        else:
            problems.extend(_one_model_problem(text, field, role, _count_of(counts, index)))
    return problems


def _one_model_problem(text: str, field: str, role: str, count: int | None) -> list[FormProblem]:
    try:
        check_model_path(text)
    except ModelPathError as problem:
        return [FormProblem(field, f"Model {role}: {problem}")]
    if count is None:
        return [
            FormProblem(
                field,
                f"Model {role} cannot be used yet. If its file is still being read, wait a "
                "moment; otherwise read the message under the field and choose another file.",
            )
        ]
    return []


def _order_problems(form: MergeForm, counts: Sequence[int | None]) -> list[FormProblem]:
    """The largest model must be A (a smaller one first loses the extra blocks of the others)."""
    _, high = models_range(form.method)
    used = [
        (index, _count_of(counts, index))
        for index, text in enumerate((form.model_a, form.model_b, form.model_c)[:high])
        if text.strip()
    ]
    known = [(index, count) for index, count in used if count is not None]
    if len(known) != len(used) or len(known) < 2:
        return []
    first = known[0][1]
    index, biggest = max(known, key=lambda item: item[1])
    if biggest <= first:
        return []
    return [
        FormProblem(
            "models",
            f"Put the largest model first: model A has {first} blocks but model "
            f"{chr(ord('A') + index)} has {biggest}. A smaller model first is refused, so that "
            "the extra blocks of the larger one are not lost. Swap them so that the model with "
            "the most blocks is A.",
        )
    ]


def _output_problems(form: MergeForm) -> list[FormProblem]:
    out = form.out.strip()
    if not out:
        return [FormProblem("out", "Choose where to save the result: a new .safetensors file.")]
    sources = [Path(text.strip()) for text in form.models()]
    try:
        check_output_destination(sources, out)
    except SafeWriteError as problem:
        return [FormProblem("out", f"The output file cannot be used. {_capital(str(problem))}")]
    return []


def _parse_problems(form: MergeForm) -> list[FormProblem]:
    """The seed and the bounds as the fields say them, each one problem in its own field."""
    checks: list[Callable[[], object]] = []
    if form.source is WeightsSource.RANDOM:
        checks.append(lambda: parse_seed(form.seed))
    state = bounds_state(form)
    if state.low_enabled:
        checks.append(lambda: parse_bound(form.low, "the lower value", "low"))
    if state.high_enabled:
        checks.append(lambda: parse_bound(form.high, "the upper value", "high"))
    problems: list[FormProblem] = []
    for check in checks:
        try:
            check()
        except InvalidMergeForm as problem:
            problems.append(FormProblem(problem.field, str(problem)))
    return problems


def _source_problem(form: MergeForm) -> FormProblem | None:
    needs_seed = METHODS[form.method].needs_weights
    if form.source is WeightsSource.RANDOM and not form.seed.strip() and needs_seed:
        return FormProblem(
            "seed",
            "Type a seed for the random weights: a whole number such as 42. The same seed "
            "always gives the same weights.",
        )
    name = form.preset.strip()
    if form.source is WeightsSource.PRESET and name and name not in PRESETS:
        return FormProblem(
            "preset", f"{short_text(name)} is not a preset. Choose one from the list."
        )
    return None


def _weights_problems(form: MergeForm, block_count: int | None) -> list[FormProblem]:
    problems = _parse_problems(form)
    given = _source_problem(form)
    if given is not None:
        problems.append(given)
    if problems:
        return problems
    choice = weights_choice(form)
    if choice is None:
        if METHODS[form.method].needs_weights:
            return [
                FormProblem(
                    "weights",
                    f"{method_label(form.method)} needs weights, and none are given: a silent "
                    "default would be a guess. Choose a preset, write the weights in Advanced "
                    "mode (for example global=0.5 for half of B), or use random weights.",
                )
            ]
        return []
    if block_count is None or block_count not in GENERATIONS:
        return []  # model A is not known yet: the weights are read when it is
    try:
        choice.build(build_profile(GENERATIONS[block_count]))
    except WeightsError as problem:
        return [FormProblem("weights", _capital(str(problem)))]
    return []


def _choice_problems(form: MergeForm) -> list[FormProblem]:
    problems = []
    if form.precision not in (KEEP_PRECISION, *PRECISIONS):
        problems.append(
            FormProblem(
                "precision",
                f"{short_text(form.precision)} is not a precision. Choose one from the list.",
            )
        )
    if form.new_blocks not in NEW_BLOCKS_MODES:
        problems.append(
            FormProblem(
                "new_blocks",
                f"{short_text(form.new_blocks)} is not a way of filling the new blocks. Choose "
                "one from the list.",
            )
        )
    return problems


def validate_form(form: MergeForm, block_counts: Sequence[int | None]) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run.
    `block_counts` holds, per model field, the block count of the file there (None: not known)."""
    if form.method not in METHODS:
        return (
            FormProblem(
                "method",
                f"{short_text(form.method)} is not a method. Choose one of: {', '.join(METHODS)}.",
            ),
            *_choice_problems(form),
        )
    return (
        *_model_problems(form, block_counts),
        *_order_problems(form, block_counts),
        *_output_problems(form),
        *_weights_problems(form, _count_of(block_counts, 0)),
        *_choice_problems(form),
    )
