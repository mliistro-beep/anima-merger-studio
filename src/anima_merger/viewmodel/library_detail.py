"""The detail of a training on the Library page, for the file shown: General, Training and Tags.

Every row carries the reliability of what it says, with the labels of the other pages: what is
measured from the weights is certain, what the training tool wrote in the file is probable, a
generation guessed from the blocks is to verify on Anima. Texts from the file are shown as they
are by the widgets (plain text, never HTML).
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_format import format_size
from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.safety_types import Reliability
from anima_merger.i18n import N_, t
from anima_merger.library.model import FileFacts
from anima_merger.library.runs import Run

CERTAIN = RELIABILITY_LABELS[Reliability.CERTAIN]
PROBABLE = RELIABILITY_LABELS[Reliability.PROBABLE]
TO_VERIFY = RELIABILITY_LABELS[Reliability.TO_VERIFY]

_HOW = {
    "given": N_("given by the file"),
    "stamp": N_("written by this app when it remapped the file"),
    "guess": N_("the smallest generation that holds its blocks"),
}
_HOW_RELIABILITY = {"given": CERTAIN, "stamp": CERTAIN, "guess": TO_VERIFY}
_GROUPS = {
    "training": N_("Training"),
    "dataset": N_("Dataset"),
    "noise": N_("Noise and timesteps"),
    "base_model": N_("Base model"),
    "times": N_("Times (UTC)"),
    "tool": N_("Tool"),
}


@dataclass(frozen=True)
class DetailRow:
    label: str
    value: str
    reliability: str = ""  # one of the reliability labels, "" for plain facts (a path)
    heading: bool = False  # the title of a group of rows
    folder: Path | None = None  # a folder the row can open (an identical copy)


@dataclass(frozen=True)
class EpochRow:
    path: Path
    name: str
    epoch: str
    size: str
    marks: tuple[str, ...]  # shown, chosen


def _range(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "-"
    return f"{low:g}" if low == high else f"{low:g}-{high:g}"


def _generation(facts: FileFacts) -> DetailRow:
    if facts.blocks is None:
        return DetailRow(t("Generation"), t("not known"), TO_VERIFY)
    blocks = t("{count} blocks", count=facts.blocks)
    if facts.blocks_how is None:
        return DetailRow(t("Generation"), blocks, TO_VERIFY)
    how = facts.blocks_how
    return DetailRow(t("Generation"), f"{blocks}, {t(_HOW[how])}", _HOW_RELIABILITY[how])


def general_rows(facts: FileFacts, copies: tuple[Path, ...] = ()) -> tuple[DetailRow, ...]:
    """What the file is: names, generation, format, rank, alpha, hash, identical copies."""
    rows = [DetailRow(t("File"), str(facts.path)), DetailRow(t("Size"), format_size(facts.size))]
    if facts.problem is not None:
        return (*rows, DetailRow(t("Not readable as a LoRA"), facts.problem, CERTAIN))
    if facts.made_by_app:
        text = t("remapped, resized, merged or fixed: its stamp or recipe is in the file")
        rows.append(DetailRow(t("Made by this app"), text, CERTAIN))
    if facts.title is not None:
        rows.append(DetailRow(t("Real name"), facts.title, PROBABLE))
    if facts.epoch is not None:
        rows.append(DetailRow(t("Epoch"), str(facts.epoch), PROBABLE))
    if facts.steps is not None:
        rows.append(DetailRow(t("Steps"), str(facts.steps), PROBABLE))
    rows += [
        _generation(facts),
        DetailRow(t("Format"), facts.file_format or "/".join(facts.variants) or "-", CERTAIN),
        DetailRow(t("Rank"), _range(facts.rank_min, facts.rank_max), CERTAIN),
        DetailRow(t("Alpha"), _range(facts.alpha_min, facts.alpha_max), CERTAIN),
        DetailRow(t("Modules"), str(facts.modules), CERTAIN),
        DetailRow(t("Text encoder part"), t("yes") if facts.text_encoder else t("no"), CERTAIN),
    ]
    if facts.sha256 is not None:
        rows.append(DetailRow(t("SHA-256"), facts.sha256, CERTAIN))
    label = t("Identical copy (double-click opens its folder)")
    rows += [DetailRow(label, str(path), CERTAIN, folder=path.parent) for path in copies]
    return tuple(rows)


def training_rows(facts: FileFacts) -> tuple[DetailRow, ...]:
    """The settings the training tool declared, by group (probable)."""
    rows: list[DetailRow] = []
    group = None
    for item in facts.settings:
        if item.group != group:
            group = item.group
            rows.append(DetailRow(t(_GROUPS[group]), "", heading=True))
        value = t("not readable") if item.value is None else item.value
        if item.shortened:
            value = t("{value} (shortened)", value=value)
        rows.append(DetailRow(item.key, value, PROBABLE))
    return tuple(rows)


def tag_rows(facts: FileFacts) -> tuple[DetailRow, ...]:
    """The images of the dataset and the most frequent tags of the captions (probable)."""
    rows = []
    if facts.images is not None:
        rows.append(DetailRow(t("Images of the dataset"), str(facts.images), PROBABLE))
    rows += [DetailRow(entry.tag, str(entry.count), PROBABLE) for entry in facts.tags]
    return tuple(rows)


def epoch_label(row: EpochRow) -> str:
    """One line for the drop-down of the epochs: name, epoch number, size and marks."""
    parts = [row.name]
    if row.epoch:
        parts.append(t("epoch {number}", number=row.epoch))
    parts.append(row.size)
    if row.marks:
        parts.append(", ".join(row.marks))
    return " - ".join(parts)


def epoch_rows(run: Run) -> tuple[EpochRow, ...]:
    """The files of the training in epoch order, with the shown and the chosen one marked."""
    rows = []
    for facts in run.files:
        marks = (
            t("shown") if facts == run.shown else "",
            t("chosen") if facts == run.chosen else "",
        )
        epoch = "" if facts.epoch is None else str(facts.epoch)
        rows.append(
            EpochRow(
                facts.path,
                facts.name,
                epoch,
                format_size(facts.size),
                tuple(mark for mark in marks if mark),
            )
        )
    return tuple(rows)
