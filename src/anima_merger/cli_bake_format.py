"""The text of the `bake` command: what was understood, what was found, what was made.

Plain strings only (no printing, no I/O). Everything that comes from a file or from the user goes
through `safe_text`, and the echo shows every resolved value in the form the user can type back.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import format_size, safe_text
from anima_merger.cli_op_format import finding_text, written_line
from anima_merger.core.lora_apply_prepare import Prepared, PreparedLora
from anima_merger.core.lora_apply_request import BakeRequest
from anima_merger.core.lora_apply_result import BakeResult
from anima_merger.core.lora_te_plan import TePart
from anima_merger.core.lora_te_split import Removal, WrittenFile
from anima_merger.core.safety_types import Code, Finding
from anima_merger.core.weights_text import format_weights

_KEPT = "keep (each tensor keeps the type stored in the checkpoint)"
_KEEP_TE_HINT = (
    " To keep that part, run again with --te-dir FOLDER: it is saved there as NAME-te.safetensors"
)
_SAVED_TE_HINT = " It is saved as a separate file (see 'Text encoder files')"
# What the disk space line calls the two things `bake` writes: the first is singular.
RESULT_NAME = "the result"
TE_FILES_NAME = "the text encoder files"


def _generation(item: PreparedLora) -> str:
    text = f"made for {item.made_for} blocks"
    if item.origin.from_stamp:
        text += " (from the remap stamp of the file)"
    elif item.origin.assumed:
        text += " (a guess from its blocks; give --source-blocks if you know it)"
    else:
        text += " (as you said)"
    if item.remapped:
        text += ", moved in memory to the checkpoint's generation"
    return text


def understood_lines(
    request: BakeRequest, prepared: Prepared, dest: Path, te_dir: Path | None
) -> list[str]:
    """What the command understood: checkpoint, each LoRA, precision, prefix, destination."""
    model = prepared.checkpoint.model
    precision = _KEPT if request.precision is None else request.precision.value
    prefix = f"kept from the checkpoint ({model.prefix})"
    if request.output_prefix is not None:
        prefix = request.output_prefix
    lines = [
        f"Bake: {len(request.loras)} LoRA{'' if len(request.loras) == 1 else 's'} into "
        f"{safe_text(request.checkpoint.path.name)} ({model.block_count} blocks)"
    ]
    for number, item in enumerate(prepared.loras, start=1):
        entry = item.entry
        lines += [
            f"  LoRA {number}: {safe_text(entry.header.path.name)}  strength {entry.strength:g}",
            f"    Weights: {safe_text(format_weights(entry.weights))}",
            f"    Generation: {_generation(item)}",
        ]
    lines += [
        f"  Output: {safe_text(str(dest))}",
        f"  Precision: {precision}",
        f"  Output prefix: {prefix}",
        f"  Hash of the sources: {'yes' if request.hash_sources else 'no (--no-hash)'}",
        "  Text encoder files: "
        + ("not saved (no --te-dir)" if te_dir is None else safe_text(str(te_dir))),
    ]
    return lines


def bake_finding_text(finding: Finding, *, saving_te: bool) -> str:
    """A finding with its reliability label; the text encoder warning says how to keep the part."""
    text = finding_text(finding)
    if finding.code is not Code.LORA_HAS_TEXT_ENCODER:
        return text
    hint = _SAVED_TE_HINT if saving_te else _KEEP_TE_HINT
    head, _, label = text.rpartition(" (reliability")
    return f"{head}.{hint} (reliability{label}"


def te_plan_lines(parts: Sequence[TePart]) -> list[str]:
    """The text encoder files that would be written, one line each."""
    if not parts:
        return ["Text encoder files: none of the LoRAs has a text encoder part."]
    return ["Text encoder files:"] + [
        f"  {safe_text(part.header.path.name)} -> {safe_text(str(part.dest))} "
        f"({part.module_count} modules, strength not applied)"
        for part in parts
    ]


def space_line(needed: int, free: int, folder: Path, names: Sequence[str]) -> str:
    """The disk space the things in `names` need together in `folder` against the free one."""
    alone = len(names) == 1 and names[0] == RESULT_NAME
    return (
        f"Disk space: {' and '.join(names)} {'needs' if alone else 'need'} about "
        f"{format_size(needed)}; {format_size(free)} free in {safe_text(str(folder))}"
    )


def cleanup_lines(dest: Path, written: Sequence[WrittenFile], removal: Removal | None) -> list[str]:
    """What is on disk after a bake failed or was cancelled, said truthfully.

    `removal` is None when the checkpoint was already published: nothing is removed then.
    """
    te = [safe_text(str(file.path)) for file in written]
    if removal is None:
        lines = [
            f"The checkpoint was already written before this stopped: {safe_text(str(dest))}. "
            "Check it before using it (inspect it, or write it again)."
        ]
        lines += [f"Text encoder file kept: {path}" for path in te]
        return lines
    lines = [f"Text encoder file removed: {safe_text(str(path))}" for path in removal.removed]
    lines += [
        f"Text encoder file left in place: {safe_text(str(path))} (it is not the file this run "
        "wrote)"
        for path in removal.left_in_place
    ]
    lines += [
        f"Could not remove {safe_text(str(path))}: delete it by hand" for path in removal.failed
    ]
    if not (removal.left_in_place or removal.failed):
        lines.append("Nothing was left behind: no checkpoint and no text encoder file.")
    return lines


def check_summary(errors: int, warnings: int) -> str:
    """The last line of `--check`."""
    found = f"{errors} error{'' if errors == 1 else 's'} and {warnings} warning" + (
        "" if warnings == 1 else "s"
    )
    if errors:
        return f"Check failed: {found}. The bake would not start. Nothing was created."
    return f"Check passed: {found}. Nothing was created."


def result_lines(
    result: BakeResult, size: int | None, te_files: Sequence[Path], *, warned: bool
) -> list[str]:
    """The end of a bake: the file, the counts, the rounding loss and the text encoder part."""
    stats = result.stats
    lines = [
        written_line(result.path, size),
        f"Tensors: {stats.changed} changed by the LoRAs, {stats.copied} copied "
        f"({stats.reencoded} written in another type than stored).",
    ]
    skipped = stats.skipped_weight_zero + stats.skipped_copy_weights
    if skipped:
        lines.append(
            f"Modules not applied: {stats.skipped_weight_zero} with weight 0, "
            f"{stats.skipped_copy_weights} where the weights say to copy the tensor."
        )
    rounding = result.rounding
    if rounding.measured:
        lines.append(
            f"Rounding loss of the update over {rounding.measured} tensors: mean "
            f"{rounding.mean:.1%}, worst {rounding.worst:.1%} "
            f"({safe_text(str(rounding.worst_name))}). An estimate of the numbers, not of the "
            "images."
        )
    lines += _text_encoder_lines(result, te_files)
    lines.append("The recipe is saved inside the file: see it with 'anima-merger recipe FILE'.")
    if warned:
        lines.append("See the warnings above for what is unverified.")
    return lines


def _text_encoder_lines(result: BakeResult, te_files: Sequence[Path]) -> list[str]:
    if te_files:
        return [f"Text encoder part saved: {safe_text(str(path))}" for path in te_files]
    return [
        f"Text encoder part left out: {safe_text(item.path.name)} ({item.module_count} modules)"
        for item in result.text_encoder_left_out
    ]
