"""The blocks `blocks` works on: the list a user writes (`0-10,18-27`), the groups made of the
blocks a LoRA has weights in, and how a set of blocks is written in a label.

Standard library and the base error only, so that building the command line never loads pydantic
or torch. What depends on the files (the block count, the blocks a LoRA touches) is checked where
the cells are made (`blocks_cells.py`).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.grid_axes import MAX_CELLS

EXTRA_CELLS = 2  # the reference and the LoRA off
MAX_BLOCK_NUMBER = 256  # blocks are numbered below this (the request's MAX_BLOCKS; a test compares)
MAX_BLOCK_DIGITS = 3
LIST_EXAMPLE = "0-10,18-27"
_ITEM = re.compile(rf"([0-9]{{1,{MAX_BLOCK_DIGITS}}})(?:-([0-9]{{1,{MAX_BLOCK_DIGITS}}}))?")


class BlockListError(AnimaMergerError):
    """The blocks asked for cannot be used; the message says what to write."""


@dataclass(frozen=True)
class BlockItem:
    """One item of the list: the blocks `first` to `last`, both included."""

    first: int
    last: int

    @property
    def blocks(self) -> range:
        return range(self.first, self.last + 1)

    @property
    def text(self) -> str:
        return str(self.first) if self.first == self.last else f"{self.first}-{self.last}"


def _item(text: str, option: str, hint: str, *, bounded: bool) -> BlockItem:
    found = _ITEM.fullmatch(text)
    if found is None:
        raise BlockListError(
            f"{option}: {text[:40]!r} is not a block or a range of blocks. Write whole numbers "
            f"from 0, a range as FIRST-LAST, items separated by commas, for example {LIST_EXAMPLE} "
            f"({hint})"
        )
    first = int(found.group(1))
    last = first if found.group(2) is None else int(found.group(2))
    if last < first:
        raise BlockListError(
            f"{option}: the range {text!r} ends before it starts. Write the lower block first "
            f"(for example {last}-{first})"
        )
    if bounded and last >= MAX_BLOCK_NUMBER:
        raise BlockListError(
            f"{option}: the block {last} cannot exist (blocks are numbered from 0 to "
            f"{MAX_BLOCK_NUMBER - 1}). Choose lower blocks"
        )
    return BlockItem(first, last)


def _parse_items(
    text: str, option: str, hint: str, *, one_cell_each: bool
) -> tuple[BlockItem, ...]:
    if not text.strip():
        raise BlockListError(
            f"{option} is empty. Write the blocks to try, for example {LIST_EXAMPLE}"
        )
    parts = text.split(",")
    if one_cell_each:
        check_cell_count(len(parts), option)  # before any item is read
    elif len(parts) > MAX_BLOCK_NUMBER:  # a selection has no more items than the model has blocks
        raise BlockListError(
            f"{option} lists {len(parts)} items and the limit is {MAX_BLOCK_NUMBER}. Give at "
            "most that many, or write ranges like 0-27 instead of single blocks"
        )
    twice_effect = ", which would make the same image twice" if one_cell_each else ""
    items = []
    seen: set[str] = set()
    for part in parts:
        if not part.strip():
            raise BlockListError(
                f"{option} has an empty item (two commas in a row, or one at the end). Remove "
                f"the extra comma: for example {LIST_EXAMPLE}"
            )
        item = _item(part.strip(), option, hint, bounded=not one_cell_each)
        if item.text in seen:
            raise BlockListError(
                f"{option} lists {item.text} twice{twice_effect}. Give each item once"
            )
        seen.add(item.text)
        items.append(item)
    return tuple(items)


def parse_block_list(text: str) -> tuple[BlockItem, ...]:
    """The items of `text`; BlockListError when it is not a list like `0-10,18-27` or when an
    item is given twice (it would make the same image twice)."""
    return _parse_items(text, "--blocks", "each item makes one image", one_cell_each=True)


def parse_block_selection(text: str, option: str = "--scale-blocks") -> tuple[BlockItem, ...]:
    """The items of `text`, which together are ONE selection of blocks (the items may overlap);
    BlockListError when it is not a list like `8-11,16-19` or when an item is given twice."""
    return _parse_items(
        text, option, "all the items together are one selection", one_cell_each=False
    )


def split_groups(blocks: Sequence[int], count: int) -> tuple[tuple[int, ...], ...]:
    """`blocks` (in increasing order) cut into `count` runs of consecutive items, as even as
    possible (the first ones take the extra blocks); BlockListError when that cannot be."""
    if count < 1:
        raise BlockListError(f"--groups needs 1 or more groups, not {count}")
    if not blocks:
        raise BlockListError(
            "the LoRA has no weights in any block of the model, so there is nothing to analyse. "
            "Check that the LoRA is made for this generation of Anima"
        )
    if count > len(blocks):
        raise BlockListError(
            f"--groups {count} is more than the {len(blocks)} blocks the LoRA has weights in: "
            f"at most {len(blocks)} groups can be made. Give a lower number, or use --blocks"
        )
    size, extra = divmod(len(blocks), count)
    groups = []
    start = 0
    for number in range(count):
        end = start + size + (1 if number < extra else 0)
        groups.append(tuple(blocks[start:end]))
        start = end
    return tuple(groups)


def runs_text(blocks: Sequence[int]) -> str:
    """`blocks` (in increasing order) as runs: `0-3,5-6`, a lone block as its number."""
    runs: list[list[int]] = []
    for block in blocks:
        if runs and block == runs[-1][-1] + 1:
            runs[-1].append(block)
        else:
            runs.append([block])
    return ",".join(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}" for run in runs)


def value_text(value: float) -> str:
    """`value` as it is written in a label and in the metadata: the shortest text that gives the
    same number back (so two values are never written alike), a whole number without `.0`, and a
    -0 as 0."""
    text = repr(value + 0.0)  # + 0.0: a -0 is written 0
    return text.removesuffix(".0")


def check_cell_count(count: int, what: str) -> None:
    """BlockListError when `count` images of `what`, with the reference and the LoRA off, are
    more than a grid can make."""
    total = count + EXTRA_CELLS
    if total > MAX_CELLS:
        raise BlockListError(
            f"{what} would make {total} cells (with the reference and the LoRA off) and the "
            f"limit is {MAX_CELLS}. Give at most {MAX_CELLS - EXTRA_CELLS}"
        )
