"""The texts of `generate --merge`: the merge as the summary shows it, and the ready `merge` line
that saves the merged model when the image is liked.

Plain strings only (no printing, no I/O); what comes from a file or from the user goes through
`safe_text`. A file name that `safe_text` would change is not put in a ready line (see
`cli_ready_command`).
"""

import shlex

from anima_merger.cli_format import safe_text
from anima_merger.cli_merge_format import role_label
from anima_merger.cli_merge_options import DEFAULT_NEW_BLOCKS
from anima_merger.cli_ready_command import UNUSUAL_NAME_NOTE, ready_path
from anima_merger.core.arch import AnimaModel
from anima_merger.core.merge_request import MergeRequest
from anima_merger.core.weights_text import format_weights
from anima_merger.preview.merge_build import MERGE_PRECISION
from anima_merger.preview.request import MergeUse

SAVED_AS = "MERGED.safetensors"
NOT_SAVED = "The merged model is not saved"
TITLE = "Merge (temporary, the merged model is not saved): {method}"


def _option(flag: str, value: object) -> list[str]:
    return [] if value is None else [flag, shlex.quote(str(value))]


def ready_merge_command(use: MergeUse, out: str = SAVED_AS) -> str | None:
    """The `anima-merger merge` line that writes the same model to the file `out`, or None when a
    file name or the weights text have characters that cannot be shown ready. `out` is a name
    that the caller made (it is quoted for a shell, not checked)."""
    names = [ready_path(path) for path in use.sources]
    weights = None if use.weights is None else shlex.quote(use.weights)
    if None in names or (use.weights is not None and safe_text(use.weights) != use.weights):
        return None
    words = ["anima-merger", "merge", *(name for name in names if name is not None)]
    words += ["--method", shlex.quote(use.method), "--precision", MERGE_PRECISION.value]
    # --opt=value: a weights text that starts with a dash is not taken for an option
    words += [] if weights is None else [f"--weights={weights}"]
    words += _option("--preset", use.preset) + _option("--random-seed", use.random_seed)
    words += _option("--low", use.low) + _option("--high", use.high)
    words += (
        []
        if use.new_blocks == DEFAULT_NEW_BLOCKS
        else ["--new-blocks", shlex.quote(use.new_blocks)]
    )
    return " ".join([*words, "--out", shlex.quote(out)])


def keep_lines(use: MergeUse) -> list[str]:
    """How to save the merged model: the ready line, or a note when it cannot be shown."""
    ready = ready_merge_command(use)
    if ready is None:
        return [
            f"{NOT_SAVED}. To keep it, use 'anima-merger merge' with the same sources, method "
            f"and weights and --out {SAVED_AS}; {UNUSUAL_NAME_NOTE}"
        ]
    return [
        f"{NOT_SAVED}. To keep it, run this (change {SAVED_AS} to a name of your choice):",
        f"  {ready}",
    ]


def merge_lines(
    request: MergeRequest, model: AnimaModel, use: MergeUse, *, valid: bool = True
) -> list[str]:
    """What was understood of the merge: the sources by role, the weights and the new blocks,
    then the model that comes out, and how to save it; not when the checks of the merge found
    errors (`valid` False), since that line would fail the same way."""
    lines = [TITLE.format(method=request.method)]
    first = request.inputs[0].path.name
    lines.append(
        f"  {role_label(request.method, 0)}: {safe_text(first)} "
        f"({model.generation}, {model.block_count} blocks)"
    )
    lines += [
        f"  {role_label(request.method, index)}: {safe_text(header.path.name)}"
        for index, header in enumerate(request.inputs)
        if index
    ]
    lines += [
        f"  Weights: {safe_text(format_weights(request.weights))}",
        f"  New blocks: {request.new_blocks}",
    ]
    if request.seed is not None:
        lines.append(f"  Seed: {request.seed}")
    lines.append(f"Model: the merge above, {model.block_count} blocks")
    return [*lines, *keep_lines(use)] if valid else lines
