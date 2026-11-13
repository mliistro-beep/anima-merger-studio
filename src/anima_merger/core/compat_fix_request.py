"""What a conflict fix is asked to do: remove from one LoRA what it has in common with another.

Two LoRAs are given. The REFERENCE is kept as it is; the other, the one to FIX, is written again
as a new LoRA without the part of its update that lies along the update of the reference (a
projection, as in NP-LoRA, arXiv 2511.11051; see `core.compat_fix_math`). A `CompatFixRequest` is
immutable and checked when it is made:

- `side`: `"output"` (the default) removes the part along the output directions of the reference
  and changes only the `up` matrices; `"input"` (as in the paper) removes the part along its input
  directions and changes only the `down` matrices. On LoRAs trained from the same initialisation
  (the same seed) the `down` matrices may share most of their input directions, and the input side
  then erases much of an unrelated LoRA; the output side did not on the few real LoRAs measured
  (the numbers are `compat_fix_thresholds.SAME_SEED_MEASURE`, quoted in the messages). That is a
  measure; that the images improve is to verify on Anima;
- `amount`, from 0 (nothing is removed) to 1 (all of the common part, the default). The soft
  projection of the paper is the amount 1/3 (`compat_fix_thresholds.PAPER_SOFT_AMOUNT`);
- `directions`: `"all"` (the default) or a whole number N from 1 to `MAX_FIX_RANK`, how many of
  the strongest directions of the reference are removed in each module (a module that has fewer
  loses all of its own);
- `blocks`: None (the default: every module both LoRAs have, also those outside the main blocks)
  or a set of main-block numbers: only the modules of those blocks are corrected, everything
  else is copied (converted if the output precision is different). That the numbers exist in the
  generation of the LoRAs is checked when the LoRAs are recognized (`FixBlocksOutOfRange`);
- the options of the output as in `lora-merge` and `lora-resize`: `precision` (None keeps the
  type the LoRA to fix is stored in), `metadata` (by default `first`: the metadata of the LoRA to
  fix, without what the fix makes false) and `hash_sources`;
- `reference_source_blocks` and `fix_source_blocks`: the generation each LoRA was made for, as
  `source_blocks` of a merge entry (else the stamp of the file, else a guess from its blocks).

The two files must be different (by identity: a link to the same file counts as the same).
"""

from dataclasses import dataclass
from typing import Final, Literal

from anima_merger.core.compat_fix_errors import FixSameFile, InvalidCompatFixRequest
from anima_merger.core.compat_fix_thresholds import (
    FULL_AMOUNT,
    MAX_FIX_RANK,
    NO_AMOUNT,
    PAIR_STRENGTH,
    PAPER_SOFT_AMOUNT,
    SAME_SEED_MEASURE,
)
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.lora_findings import file_identity
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry, MetadataMode
from anima_merger.core.lora_rank_rules import is_finite_number
from anima_merger.core.messages import message
from anima_merger.core.precision import Precision

ALL_DIRECTIONS: Final = "all"
OUTPUT_SIDE: Final = "output"
INPUT_SIDE: Final = "input"
Directions = int | Literal["all"]
Side = Literal["output", "input"]
_SIDES: Final = (OUTPUT_SIDE, INPUT_SIDE)


@dataclass(frozen=True)
class CompatFixRequest:
    """The inputs and options of one conflict fix; see the module text."""

    reference: SafetensorsHeader
    fix: SafetensorsHeader
    amount: float = FULL_AMOUNT
    directions: Directions = ALL_DIRECTIONS
    side: Side = OUTPUT_SIDE
    blocks: frozenset[int] | None = None
    precision: Precision | None = None
    metadata: MetadataMode = MetadataMode.FIRST
    hash_sources: bool = True
    reference_source_blocks: int | None = None
    fix_source_blocks: int | None = None

    def __post_init__(self) -> None:
        self._check_files()
        self._check_amount()
        self._check_directions()
        self._check_side()
        object.__setattr__(self, "blocks", _checked_blocks(self.blocks))
        merge = self.merge_request()  # the options of the output are checked by the merge request
        object.__setattr__(self, "metadata", merge.metadata)

    def _check_files(self) -> None:
        if not (
            isinstance(self.reference, SafetensorsHeader)
            and isinstance(self.fix, SafetensorsHeader)
        ):
            raise InvalidCompatFixRequest(
                "the reference and the LoRA to fix must be safetensors headers read with "
                "read_header. Read each file and pass its header"
            )
        if file_identity(self.reference.path) == file_identity(self.fix.path):
            raise FixSameFile(
                message(
                    self.fix.path,
                    "the reference and the LoRA to fix are the same file, so there is nothing "
                    "to remove",
                    "Choose two different LoRAs",
                )
            )

    def _check_amount(self) -> None:
        amount = self.amount
        if (
            isinstance(amount, bool)
            or not isinstance(amount, int | float)
            or not is_finite_number(amount)  # a huge integer is not finite either
            or not NO_AMOUNT <= amount <= FULL_AMOUNT
        ):
            raise InvalidCompatFixRequest(
                f"the amount must be a number from 0 to 1, not {short_text(amount)}. Use 1 to "
                "remove all the part the two LoRAs have in common, a smaller number to remove "
                f"only a share of it ({PAPER_SOFT_AMOUNT:.2f} is the soft projection of the "
                "paper), or 0 to change nothing"
            )

    def _check_directions(self) -> None:
        directions = self.directions
        if directions == ALL_DIRECTIONS and isinstance(directions, str):
            return
        if (
            isinstance(directions, bool)
            or not isinstance(directions, int)
            or not 1 <= directions <= MAX_FIX_RANK
        ):
            raise InvalidCompatFixRequest(
                f"the directions must be 'all' or a whole number of 1 or more ({MAX_FIX_RANK} at "
                f"most: no LoRA module has more), not {short_text(directions)}. Use 'all' to "
                "remove every direction of the reference, or a number such as 4 for its 4 "
                "strongest directions in each module"
            )

    def _check_side(self) -> None:
        side = self.side
        if not (isinstance(side, str) and side in _SIDES):
            raise InvalidCompatFixRequest(
                f"the side must be 'output' or 'input', not {short_text(side)}. Use 'output' "
                "(the default) to correct the output directions of the LoRA "
                f"({SAME_SEED_MEASURE}), or 'input' to correct the input directions as in the "
                "paper"
            )

    def merge_request(self) -> LoraMergeRequest:
        """The LoRA merge request with the two LoRAs (reference first): it recognizes them and
        checks the options of the output, which are the ones a merge has."""
        return LoraMergeRequest(
            (
                MergeEntry(self.reference, PAIR_STRENGTH, None, self.reference_source_blocks),
                MergeEntry(self.fix, PAIR_STRENGTH, None, self.fix_source_blocks),
            ),
            metadata=self.metadata,
            precision=self.precision,
            hash_sources=self.hash_sources,
        )


def _checked_blocks(blocks: object) -> frozenset[int] | None:
    if blocks is None:
        return None
    wrong = InvalidCompatFixRequest(
        f"the blocks to correct must be a set of block numbers (whole numbers of 0 or more), not "
        f"{short_text(blocks)}. Give the numbers of the blocks, or none to correct every block"
    )
    if isinstance(blocks, str) or not isinstance(blocks, list | tuple | set | frozenset):
        raise wrong
    if any(isinstance(b, bool) or not isinstance(b, int) or b < 0 for b in blocks):
        raise wrong
    if not blocks:
        raise InvalidCompatFixRequest(
            "no block was chosen to correct. Give at least one block number, or none to correct "
            "every block"
        )
    return frozenset(blocks)
