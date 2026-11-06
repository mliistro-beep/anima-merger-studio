"""The destination checks shared by the operations that write a new model (merge, bake).

`check_output_destination` refuses a destination that is one of the input files, is not a new
`.safetensors` file in an existing, writable folder (models are never overwritten);
`destination_findings` turns that refusal into a finding, and `leftover_findings` warns about
unfinished `*.partial` files that an earlier run left beside the destination. Nothing is created.
"""

import os
from collections.abc import Iterable
from pathlib import Path

from anima_merger.core.atomic_file import (
    SafeWriteError,
    check_destination,
    check_folder_writable,
    check_not_protected,
    leftover_partials,
)
from anima_merger.core.io_write import SUFFIX
from anima_merger.core.messages import count_phrase, message
from anima_merger.core.safety_types import Code, Finding, error, warning


def leftover_findings(dest: str | Path | None) -> tuple[Finding, ...]:
    """A warning when an earlier interrupted run left `*.partial` files beside the destination."""
    if dest is None:
        return ()
    target = Path(os.path.abspath(dest))
    found = leftover_partials(target)
    if not found:
        return ()
    return (
        warning(
            Code.LEFTOVER_PARTIALS,
            message(
                target,
                "an earlier run that did not finish left "
                + count_phrase("unfinished file", "unfinished files", [path.name for path in found])
                + " beside the destination; they were not touched and only take disk space",
                "Delete them if no other merge is running to this folder",
            ),
        ),
    )


def check_output_destination(inputs: Iterable[Path], dest: str | Path) -> Path:
    """The absolute path of `dest` if the output may be written there, else SafeWriteError.

    The destination must not be one of `inputs`, must be a new `.safetensors` file in an
    existing folder, and the folder must look writable (an early warning only, see
    `check_folder_writable`: the real write stays authoritative).
    """
    destination = Path(os.path.abspath(dest))
    # Inputs first: "it is one of the input files" is the useful answer for a source
    check_not_protected(destination, inputs)
    check_destination(destination, overwrite=False, suffix=SUFFIX)
    check_folder_writable(destination)
    return destination


def destination_findings(inputs: Iterable[Path], dest: str | Path | None) -> tuple[Finding, ...]:
    """An error finding when `dest` is refused (see `check_output_destination`)."""
    if dest is None:
        return ()
    try:
        check_output_destination(inputs, dest)
    except SafeWriteError as problem:
        return (error(Code.DESTINATION_REFUSED, str(problem)),)
    return ()
