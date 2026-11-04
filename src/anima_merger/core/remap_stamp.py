"""The stamp a generation remap leaves in the metadata of a LoRA.

Two plain keys, each a decimal block count: `anima_merger.remapped_from_blocks` (the generation
the LoRA was first made for, as far as the app knows) and `anima_merger.remapped_to_blocks` (the
generation it was remapped to). Two numbers rather than one JSON text: any tool can show them,
each is read on its own, and no structured text from a file has to be parsed. A third key,
`anima_merger.remapped_source_assumed` with the value "1", is present only when the first
generation was a guess (the smallest one that held the blocks) and not given by the user, so a
later remap never turns the guess into a fact.

Remapping a stamped LoRA again keeps the first `from` and updates `to`, so 28 to 40 to 52 leaves
the same stamp as 28 to 52. The stamp is untrusted file content and only a default for the source
(see remap_lora_source.py): it is read only when the keys are plain ASCII digits that name known
generations with `from` below `to` (and the guess flag is exactly "1"); anything else is reported
as unreadable and ignored.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from anima_merger.core.arch import GENERATIONS

FROM_KEY = "anima_merger.remapped_from_blocks"
TO_KEY = "anima_merger.remapped_to_blocks"
ASSUMED_KEY = "anima_merger.remapped_source_assumed"
_ASSUMED_VALUE = "1"
_MAX_DIGITS = 6  # longer numbers are never a block count


@dataclass(frozen=True)
class RemapStamp:
    """The generation a LoRA was made for and the one it was remapped to.

    `assumed` is True when the first generation was only a guess (the smallest one that held the
    blocks of the file) and not given by the user: a later remap must not turn it into a fact.
    """

    from_blocks: int
    to_blocks: int
    assumed: bool = False


def _count(text: str | None) -> int | None:
    """A known block count written as plain ASCII digits, else None."""
    if text is None or not (text.isascii() and text.isdigit()) or len(text) > _MAX_DIGITS:
        return None
    value = int(text)
    return value if value in GENERATIONS else None


def read_stamp(metadata: Mapping[str, str]) -> tuple[RemapStamp | None, bool]:
    """(the stamp, whether one was present but unreadable); (None, False) when there is none."""
    if not any(key in metadata for key in (FROM_KEY, TO_KEY, ASSUMED_KEY)):
        return None, False
    first, last = _count(metadata.get(FROM_KEY)), _count(metadata.get(TO_KEY))
    flag = metadata.get(ASSUMED_KEY)
    if first is None or last is None or first >= last or flag not in (None, _ASSUMED_VALUE):
        return None, True
    return RemapStamp(first, last, flag is not None), False


def with_stamp(metadata: Mapping[str, str], stamp: RemapStamp) -> dict[str, str]:
    """A copy of `metadata` with the stamp set; an older stamp, guess flag included, is replaced."""
    kept = {key: value for key, value in metadata.items() if key != ASSUMED_KEY}
    stamped = {**kept, FROM_KEY: str(stamp.from_blocks), TO_KEY: str(stamp.to_blocks)}
    return {**stamped, ASSUMED_KEY: _ASSUMED_VALUE} if stamp.assumed else stamped
