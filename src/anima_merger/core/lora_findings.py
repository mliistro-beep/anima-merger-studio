"""Findings about the LoRAs of an operation, shared by the bake and the LoRA merge.

They need no checkpoint: a LoRA made for fewer blocks than the target is remapped in memory (or
carries a note about where its generation came from), modules outside the main blocks are not
verified on Anima, the same file given twice adds up, and the findings of several LoRAs are
reported once. `operation` is the word the messages use for what the user is doing ("bake" or
"merge").
"""

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from anima_merger.core.arch import VariantSpec
from anima_merger.core.lora_format import ParsedLora
from anima_merger.core.messages import message
from anima_merger.core.remap_lora_source import SourceChoice
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

_SHOWN_GROUPS = 4
TEST_ADVICE = "Generate a test image with and without the LoRA before trusting the result"


def remap_findings(
    path: Path,
    origin: SourceChoice,
    *,
    remapped: bool,
    target: int,
    variant: VariantSpec | None,
    operation: str,
    target_noun: str = "checkpoint",
) -> list[Finding]:
    """The remap in memory, or the note of a generation that came from the stamp or a guess.

    `origin` is where the generation of the LoRA came from, `target` the block count it is
    mapped to, `variant` the variant of the target model, if it has one, and `target_noun` what
    the target is called in the message.
    """
    made_for = origin.blocks
    notes = [text.rstrip(".") for text in origin.warnings]
    if not remapped:
        if not notes or origin.assumed:  # a guess that needs no remap changes nothing
            return []
        return [
            warning(
                Code.LORA_GENERATION_NOTE,
                message(
                    path,
                    ". ".join(notes),
                    "Check that this is the generation the LoRA was made for",
                ),
                Reliability.TO_VERIFY,
            )
        ]
    doubt = (
        f"; the {target_noun} is the {variant.label}, which changed 35 of its 52 blocks, so the "
        "LoRA probably fits it worse than the other generations"
        if variant is not None
        else ""
    )
    certain = (
        f"The mapping is certain; how well the LoRA works on the larger model is to verify{doubt}"
    )
    if origin.assumed:  # the file does not say: the smallest generation that fits is a guess
        head = (
            f"made for {made_for} blocks (a guess from its blocks: the file does not say), "
            f"remapped to {target} for this {operation}. If the LoRA was made for a larger "
            "model, give its real generation (source_blocks) or the result lands on the wrong "
            "layers"
        )
        parts = [head, certain]
    else:  # given, or from the stamp: its own notes say where it came from
        parts = [f"made for {made_for} blocks, remapped to {target} for this {operation}", certain]
        parts += notes
    return [
        warning(
            Code.LORA_WILL_BE_REMAPPED,
            message(path, ". ".join(parts), TEST_ADVICE),
            Reliability.TO_VERIFY,
        )
    ]


def unverified_findings(path: Path, parsed: ParsedLora) -> list[Finding]:
    """The DiT modules outside the main blocks: used as ComfyUI does, never seen working."""
    groups: dict[str, int] = {}
    for module in parsed.modules:
        if not module.target.verified:
            groups[module.target.group] = groups.get(module.target.group, 0) + 1
    if not groups:
        return []
    total = sum(groups.values())
    listed = ", ".join(
        f"{group}: {count}" for group, count in sorted(groups.items())[:_SHOWN_GROUPS]
    )
    noun = "module" if total == 1 else "modules"
    return [
        warning(
            Code.LORA_UNVERIFIED_MODULES,
            message(
                path,
                f"{total} {noun} of this LoRA are outside the main blocks ({listed}); they are "
                "applied like the others, as ComfyUI does, but no loader was verified to apply "
                "them for Anima",
                TEST_ADVICE,
            ),
            Reliability.PROBABLE,
        )
    ]


def file_identity(path: Path) -> tuple[int, int] | Path:
    """(device, inode) of a file, so links and the same path count as one; else its full path."""
    try:
        info = os.stat(path)
    except OSError:
        return Path(os.path.abspath(path))
    return (info.st_dev, info.st_ino)


def repeat_findings(paths: Sequence[Path]) -> list[Finding]:
    """A warning for each LoRA file given more than once (links and the same path included)."""
    first: dict[object, Path] = {}
    counts: dict[object, int] = {}
    for path in paths:
        key = file_identity(path)
        first.setdefault(key, path)
        counts[key] = counts.get(key, 0) + 1
    return [
        warning(
            Code.SAME_FILE_TWICE,
            message(
                first[key],
                f"this LoRA was given {count} times, so its updates add up (as a higher "
                "strength would, or the different block weights of each time)",
                "Remove the repeated one if that is not what you want",
            ),
        )
        for key, count in counts.items()
        if count > 1
    ]


def unique_findings(findings: Iterable[Finding]) -> tuple[Finding, ...]:
    """The findings with repeats removed (a Turbo checkpoint is reported once, not per LoRA)."""
    seen: set[tuple[Code, str]] = set()
    unique = []
    for finding in findings:
        if (finding.code, finding.message) not in seen:
            seen.add((finding.code, finding.message))
            unique.append(finding)
    return tuple(unique)
