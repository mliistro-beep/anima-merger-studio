"""The LoRAs of `generate`: which generation each was made for, and whether it fits the checkpoint.

A LoRA works only with the generation it was made for (28, 40 or 52 blocks): on another one its
blocks land in the wrong places. `bake` moves a LoRA made for fewer blocks in memory; an image is
made by sd-scripts, which cannot, so here such a LoRA is refused before anything starts and the
message gives the `remap` command that makes a copy for the checkpoint. The generation is decided
as `remap` decides it: the stamp `remap` leaves in the file, else the smallest generation that
holds the blocks of the file, which is a guess and is said so.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_lora_groups import LoraGroup
from anima_merger.cli_ready_command import UNUSUAL_NAME_NOTE, ready_path
from anima_merger.cli_run import failure_text
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.remap_lora_source import resolve_source
from anima_merger.core.remap_stamp import read_stamp
from anima_merger.preview.lora_block_scale import BlockScaleError, touched_blocks
from anima_merger.preview.lora_keys import Note, lora_notes

DEFAULT_STRENGTH = 1.0
_PEFT = "peft"


@dataclass(frozen=True)
class LoraPlan:
    """A LoRA of the command line, recognized. `problem` is why it cannot be used (then the
    other fields about its file are not known); `notes` are what the script says of its parts."""

    number: int
    path: Path  # as it was given
    strength: float
    made_for: int | None = None
    assumed: bool = False  # the generation is the smallest that holds its blocks (a guess)
    from_stamp: bool = False
    is_peft: bool = False
    notes: tuple[Note, ...] = ()
    blocks: tuple[int, ...] = ()  # the main blocks it has weights in, in increasing order
    problem: str | None = None


def _name(number: int, path: Path) -> str:
    return f"LoRA {number} ({safe_text(path.name)})"


def _failed(number: int, group: LoraGroup, problem: str) -> LoraPlan:
    strength = DEFAULT_STRENGTH if group.strength is None else group.strength
    return LoraPlan(number, group.path, strength, problem=f"{_name(number, group.path)}: {problem}")


def _guess_text(plan: LoraPlan) -> str:
    return (
        " (a guess: the file does not say which generation it was made for, so the smallest "
        "one that holds its blocks is used; probabile)"
        if plan.assumed
        else ""
    )


def _remap_advice(plan: LoraPlan, blocks: int) -> str:
    """The ready `remap` line, or the same with names to fill in when a name is unusual."""
    suffix = f"-{blocks}blocks.safetensors"
    source = ready_path(plan.path)
    result = ready_path(plan.path.with_name(plan.path.stem + suffix))
    if source is None or result is None:
        return (
            f"Make a copy for the checkpoint with 'anima-merger remap LORA --blocks {blocks} "
            f"--out NEW.safetensors' (LORA is this file); {UNUSUAL_NAME_NOTE}"
        )
    return (
        f"Make a copy for the checkpoint with: anima-merger remap {source} --blocks {blocks} "
        f"--out {result}"
    )


def _generation_problem(plan: LoraPlan, blocks: int) -> str | None:
    """Why a LoRA made for another generation than the checkpoint cannot be used, or None."""
    made = plan.made_for
    if made is None or made == blocks:
        return None
    start = (
        f"{_name(plan.number, plan.path)} was made for {made} blocks{_guess_text(plan)}, but "
        f"the checkpoint has {blocks} blocks, and a LoRA works only with its own generation"
    )
    if made > blocks:
        return (
            f"{start}. A LoRA cannot be moved to fewer blocks: use a checkpoint of {made} blocks, "
            "or another LoRA"
        )
    return f"{start}. {_remap_advice(plan, blocks)}"


def _main_blocks(keys: Iterable[str], blocks: int) -> tuple[int, ...]:
    """The blocks `blocks` can scale (`touched_blocks`, the definition the script uses); none for
    a checkpoint of a generation that is not known."""
    try:
        return touched_blocks(keys, blocks)
    except BlockScaleError:
        return ()


def inspect_lora(number: int, group: LoraGroup, blocks: int) -> LoraPlan:
    """The plan of one LoRA against a checkpoint of `blocks` blocks; never raises for a file
    that cannot be used, it says why in `problem`."""
    try:
        header = read_header(group.path)
    except (AnimaMergerError, OSError) as exc:
        return _failed(number, group, failure_text(exc))
    verdict = identify_lora(header)
    if not isinstance(verdict, IdentifiedLora):
        return _failed(number, group, failure_text(verdict.error))
    parsed = verdict.parsed
    choice = resolve_source(group.path, verdict, None, read_stamp(parsed.metadata)[0])
    plan = LoraPlan(
        number,
        group.path,
        DEFAULT_STRENGTH if group.strength is None else group.strength,
        made_for=choice.blocks,
        assumed=choice.assumed,
        from_stamp=choice.from_stamp,
        is_peft=parsed.file_format == _PEFT,
        notes=lora_notes(group.path.name, header.tensors),
        blocks=_main_blocks(header.tensors, blocks),
    )
    problem = _generation_problem(plan, blocks)
    return plan if problem is None else replace(plan, problem=problem)


def inspect_loras(groups: tuple[LoraGroup, ...], blocks: int) -> tuple[LoraPlan, ...]:
    return tuple(inspect_lora(n, group, blocks) for n, group in enumerate(groups, start=1))


def describe_lora(plan: LoraPlan) -> str:
    """The line of the summary for a LoRA that can be used."""
    where = "from the remap stamp of the file" if plan.from_stamp else "read from the file"
    origin = "the smallest that holds its blocks: a guess, probabile" if plan.assumed else where
    kind = "PEFT format, renamed in memory" if plan.is_peft else "kohya format"
    return (
        f"LoRA {plan.number}: {safe_text(plan.path.name)}, strength {plan.strength:g}, made for "
        f"{plan.made_for} blocks ({origin}), {kind}"
    )
