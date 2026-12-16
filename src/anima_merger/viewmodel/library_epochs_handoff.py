"""The epochs of a training of the Library handed to the Compatibility page (no Qt, M5r3b).

Analyze all epochs puts the readable epochs of the selected training, in their order, in the
epochs mode of the Compatibility page (Some files), where they are measured against each other.
Nothing starts: the user presses Measure there. The page takes from 2 to 30 epochs, the limits
of the comparison itself; a training outside them is refused with the reason. A list of other
files already on that page is replaced only after a question (`replace_epochs_question`).
"""

import os
from collections.abc import Sequence
from pathlib import Path

from anima_merger.core.compat_epochs_request import MAX_EPOCHS, MIN_EPOCHS
from anima_merger.i18n import t
from anima_merger.library.model import FileFacts
from anima_merger.viewmodel.path_text import expand_home


def epochs_to_compare(files: Sequence[FileFacts]) -> tuple[Path, ...]:
    """The epochs that can be read as LoRAs, in the order of the training."""
    return tuple(facts.path for facts in files if facts.problem is None)


def compare_refusal(files: Sequence[FileFacts]) -> str | None:
    """Why the epochs `files` of a training cannot be compared; None when they can."""
    count = len(epochs_to_compare(files))
    if count < MIN_EPOCHS:
        return t(
            "The epochs are compared when the training has at least {minimum} epochs that can "
            "be read; this one has {count}.",
            minimum=MIN_EPOCHS,
            count=count,
        )
    if count > MAX_EPOCHS:
        return t(
            "This training has {count} epochs; a comparison takes up to {maximum}. In the "
            "Compatibility page choose Some files and add the epochs you want to compare.",
            count=count,
            maximum=MAX_EPOCHS,
        )
    return None


def _key(text: str) -> str:
    return os.path.abspath(expand_home(text).strip())


def replace_epochs_question(current: Sequence[str], new: Sequence[Path]) -> str:
    """What to ask before the epoch files `current` of the Compatibility page are replaced by
    `new`; "" when the list is empty or already has the same files."""
    kept = [text for text in current if text.strip()]
    if not kept or {_key(text) for text in kept} == {os.path.abspath(path) for path in new}:
        return ""
    return t(
        "The Compatibility page already compares {old} other epoch files. Replace them with the "
        "{new} epochs of this training?",
        old=len(kept),
        new=len(new),
    )
