"""The epochs mode of the Compatibility page as plain values, what its files are, and its checks
(no Qt).

`EpochsForm` holds what the page shows: where the epochs are (one folder, or some files), the
strength, the block weights and the generation (given once: every epoch is measured the same way,
as `compat --epochs` does) and the optional base checkpoint. `look_at_epochs` reads the headers
only (the folder of up to 200 files is read the way the command reads it) and says how many epochs
there are, the name of the training and the generation they are measured on, or why they cannot
be compared; the page runs it off the window's thread. `validate_form` returns the problems in
plain words, each with its field.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from anima_merger.cli_compat_epochs import epochs_request
from anima_merger.cli_lora_groups import EpochOptions
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_epochs_prepare import prepare_epochs
from anima_merger.core.compat_epochs_request import MAX_EPOCHS, MIN_EPOCHS
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import parse_weights
from anima_merger.i18n import t
from anima_merger.viewmodel.analysis_failure import failure_text
from anima_merger.viewmodel.bake_form import (
    InvalidBakeForm,
    parse_source_blocks,
    parse_strength,
    weights_is_default,
)
from anima_merger.viewmodel.compat_form import base_problems
from anima_merger.viewmodel.form_checks import FormProblem, capital
from anima_merger.viewmodel.hidden_note import hidden_note_text
from anima_merger.viewmodel.listing import or_list

MAX_FILES: Final = MAX_EPOCHS
MIN_FILES: Final = MIN_EPOCHS


class EpochsSource(StrEnum):
    FOLDER = "folder"
    FILES = "files"


@dataclass(frozen=True)
class EpochsForm:
    source: EpochsSource = EpochsSource.FOLDER
    folder: str = ""
    files: tuple[str, ...] = ()
    strength: str = ""
    weights: str = ""
    source_blocks: str = ""
    base: str = ""


@dataclass(frozen=True)
class EpochsLook:
    """What the headers say: the epochs found and the generation they are measured on, or why
    they cannot be compared (`problem`, a sentence of the core)."""

    count: int = 0
    training: str | None = None
    target_blocks: int | None = None
    problem: str = ""
    dit_keys: tuple[str, ...] = ()  # the checkpoint keys the modules of the epochs change


def epoch_paths(form: EpochsForm) -> tuple[Path, ...]:
    """The paths the command gets: the folder alone, or the files (empty fields left out)."""
    if form.source is EpochsSource.FOLDER:
        return (Path(form.folder.strip()),) if form.folder.strip() else ()
    return tuple(Path(text.strip()) for text in form.files if text.strip())


def epoch_options(form: EpochsForm) -> EpochOptions:
    """The options given once for every epoch, as the command line holds them (the form was
    checked: a value that is not a number raises `InvalidBakeForm`)."""
    return EpochOptions(
        parse_strength(form.strength, "strength", 1),
        None if weights_is_default(form.weights) else form.weights.strip(),
        parse_source_blocks(form.source_blocks, "source-blocks", 1),
    )


def look_at_epochs(form: EpochsForm) -> EpochsLook:
    """Read the headers of the epochs of `form`; an error becomes the `problem` of the look."""
    paths = epoch_paths(form)
    try:
        chosen = parse_source_blocks(form.source_blocks, "source-blocks", 1)
        request, training = epochs_request(paths, EpochOptions(source_blocks=chosen), None)
        prepared = prepare_epochs(request.epochs)
    except InvalidBakeForm:
        return EpochsLook()  # the generation field says its own problem; nothing to look at
    except (AnimaMergerError, OSError) as error:
        return EpochsLook(problem=failure_text(error, "analysis"))
    keys = {
        module.target.weight_key for item in prepared.loras for module in item.source.parsed.modules
    }
    target = prepared.target_blocks
    return EpochsLook(len(request.epochs), training, target, "", tuple(sorted(keys)))


def _place_problems(form: EpochsForm) -> list[FormProblem]:
    if form.source is EpochsSource.FOLDER:
        if not form.folder.strip():
            text = t("Choose the folder that holds the epochs of the training.")
            return [FormProblem("folder", text)]
        return []
    count = len(epoch_paths(form))
    if count < MIN_FILES:
        text = t(
            "Add the epoch files: {minimum} to {maximum} files of one training ({count} now).",
            minimum=MIN_FILES,
            maximum=MAX_FILES,
            count=count,
        )
        return [FormProblem("files", text)]
    if count > MAX_FILES:
        text = t(
            "{count} files are in the list, but a comparison takes at most {maximum}. Remove "
            "some: every second or third epoch is enough to see the trend.",
            count=count,
            maximum=MAX_FILES,
        )
        return [FormProblem("files", text)]
    return []


def _option_problems(form: EpochsForm) -> list[FormProblem]:
    """The strength and the generation, given once for every epoch (the messages of the LoRA
    rows name a LoRA: these name the epochs)."""
    problems: list[FormProblem] = []
    try:
        strength = parse_strength(form.strength, "strength", 1)
    except InvalidBakeForm:
        text = t(
            "The strength of the epochs must be a number written with a point, such as 0.8. "
            "Type a number like that, or clear the field to use 1."
        )
        problems.append(FormProblem("strength", text))
    else:
        if strength == 0:
            text = t(
                "A strength of 0 sets every epoch to zero, so there is nothing to compare. Give "
                "a strength other than 0 (empty is 1)."
            )
            problems.append(FormProblem("strength", text))
    try:
        parse_source_blocks(form.source_blocks, "source-blocks", 1)
    except InvalidBakeForm:
        text = t(
            "The generation of the epochs (field Made for, in Advanced mode) must be {sizes} "
            "blocks, or Automatic, and {value} is not. Choose one from the list.",
            sizes=or_list(list(GENERATIONS)),
            value=short_text(form.source_blocks.strip()),
        )
        problems.append(FormProblem("source-blocks", text))
    return problems


def _weights_problems(form: EpochsForm, look: EpochsLook) -> list[FormProblem]:
    target = look.target_blocks
    if target is None or weights_is_default(form.weights):
        return []
    try:
        weights = parse_weights(build_profile(GENERATIONS[target]), form.weights)
    except WeightsError as problem:
        text = t(
            "Block weights: {problem}. They are written for the {target} blocks the epochs are "
            "measured on.",
            problem=capital(str(problem)).rstrip("."),
            target=target,
        )
        return [FormProblem("weights", text)]
    if look.dit_keys and not any(weights.weight_for(key) for key in look.dit_keys):
        text = t(
            "These block weights set every block the epochs change to zero, so there is nothing "
            "to compare. Give some block a weight above 0, or clear the weights."
        )
        return [FormProblem("weights", text)]
    return []


def validate_form(
    form: EpochsForm, look: EpochsLook | None, base_count: int | None
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run. `look` is
    what the headers of its epochs say (None: not read yet); `base_count` is the block count of
    the base checkpoint (None: not known)."""
    place = _place_problems(form)
    options = _option_problems(form)
    if place:
        return (*place, *options)
    if look is None:
        text = t("The epochs are being read. Wait a moment.")
        return (FormProblem("epochs", text), *options)
    if look.problem:
        text = t("The epochs cannot be compared: {problem}", problem=look.problem)
        return (FormProblem("epochs", text), *options)
    return (
        *options,
        *_weights_problems(form, look),
        *base_problems(form.base, base_count, look.target_blocks),
    )


def look_text(look: EpochsLook | None) -> str:
    """The line under the place of the epochs: what was found, or "" (a problem is in the list
    of problems)."""
    if look is None or look.problem or not look.count or look.target_blocks is None:
        return ""
    if look.training:
        return t(
            "{count} epochs of the training {name}, measured on {blocks} blocks.",
            count=look.count,
            name=look.training,
            blocks=look.target_blocks,
        )
    return t(
        "{count} epochs, measured on {blocks} blocks.",
        count=look.count,
        blocks=look.target_blocks,
    )


def hidden_note(form: EpochsForm) -> str:
    """The note for Simple mode: the block weights and the generation it hides, or ""."""
    found: list[str] = []
    if not weights_is_default(form.weights):
        found.append(t("block weights of every epoch ({weights})", weights=form.weights.strip()))
    if form.source_blocks.strip():
        found.append(
            t("generation of the epochs: {blocks} blocks", blocks=form.source_blocks.strip())
        )
    return hidden_note_text(found)
