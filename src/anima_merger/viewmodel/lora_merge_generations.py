"""The generation each LoRA of a Merge LoRA form was made for, and where the merge ends (no Qt).

The page decides like `core.lora_merge_prepare` (a test compares them): for each LoRA the
generation given in its row, if it is one and holds the blocks of the file; else the stamp that an
earlier remap left in the file, if it holds the blocks; else the smallest generation that holds
the blocks. The merge ends in the largest of them, and the block weights of EVERY LoRA are written
for that generation, not for the one of the LoRA (the page has no checkpoint to take it from). The
block count of a file read from its header (`counts`) and what else its header says (`facts`) come
from the model fields; a file not known yet has no generation, and then the merge has no target.
"""

from collections.abc import Sequence
from typing import Final

from anima_merger.viewmodel.bake_form import BakeLoraRow, InvalidBakeForm, parse_source_blocks
from anima_merger.viewmodel.model_summary import FileFacts

__all__: Final = ["deciding_number", "made_for_list", "target_blocks"]


def _made_for(row: BakeLoraRow, count: int, fact: FileFacts | None) -> int:
    try:
        chosen = parse_source_blocks(row.source_blocks, "source-blocks", 1)
    except InvalidBakeForm:
        chosen = None  # the row says its own problem; here it counts as Automatic
    if chosen is not None and chosen >= count:
        return chosen
    stamp = None if fact is None else fact.remap_stamp_to
    if stamp is not None and stamp >= count:
        return stamp
    return count


def made_for_list(
    rows: Sequence[BakeLoraRow], counts: Sequence[int | None], facts: Sequence[FileFacts | None]
) -> list[int | None]:
    """The generation of each row (None: its file is not known yet)."""
    found: list[int | None] = []
    for index, row in enumerate(rows):
        count = counts[index] if index < len(counts) else None
        fact = facts[index] if index < len(facts) else None
        found.append(None if count is None else _made_for(row, count, fact))
    return found


def target_blocks(made_for: Sequence[int | None]) -> int | None:
    """The generation the merge ends in (the largest), or None when no LoRA is known or some
    LoRA's file is not known yet (its generation could be the largest)."""
    if not made_for or any(blocks is None for blocks in made_for):
        return None
    return max(blocks for blocks in made_for if blocks is not None)


def deciding_number(made_for: Sequence[int | None], target: int) -> int:
    """The number (from 1) of the first LoRA made for the generation the merge ends in."""
    return next(number for number, blocks in enumerate(made_for, start=1) if blocks == target)
