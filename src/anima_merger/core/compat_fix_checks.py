"""The refusals of a conflict fix that need the headers only (no torch, no tensor is read).

Raised, with messages that say what to do: `FixGenerationsDiffer` (the two LoRAs are of different
generations: the fix does not remap), `FixBlocksOutOfRange` (a block number that does not exist),
`LoraSizesDiffer` (a module with other sizes: other models) and `FixRankTooLarge` (a module with a
rank above `MAX_FIX_RANK` in either LoRA, in every module the fix corrects or measures as a pair,
see `core.compat_fix_plan` and `core.compat_fix_thresholds`). They are made before
anything is read, so a refusal costs nothing. `NothingToCorrect` is raised by the plan, which
knows what happens to each module.
"""

from collections.abc import Sequence

from anima_merger.core.compat_fix_errors import (
    FixBlocksOutOfRange,
    FixGenerationsDiffer,
    FixRankTooLarge,
)
from anima_merger.core.compat_fix_request import CompatFixRequest
from anima_merger.core.compat_fix_thresholds import MAX_FIX_RANK
from anima_merger.core.io import short_text
from anima_merger.core.lora_format import LoraModule
from anima_merger.core.lora_merge_errors import LoraSizesDiffer
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.messages import message

REFERENCE, FIXED = 0, 1  # the positions of the two LoRAs in the prepared merge
_ADVICE_BLOCKS = "Choose block numbers in that range"


def check_generations(prepared: PreparedMerge) -> None:
    reference, fixed = prepared.loras
    if reference.made_for == fixed.made_for:
        return
    raise FixGenerationsDiffer(
        message(
            fixed.entry.header.path,
            f"this LoRA was made for {fixed.made_for} blocks and the reference "
            f"{str(reference.entry.header.path)!r} for {reference.made_for}: the fix does not "
            "remap LoRAs between generations",
            "Remap the smaller one to the generation of the other first (the remap command), "
            "then fix again",
        )
    )


def check_blocks(request: CompatFixRequest, prepared: PreparedMerge) -> None:
    count = prepared.target_blocks
    wrong = sorted(b for b in request.blocks or () if b >= count)
    if not wrong:
        return
    listed = ", ".join(str(b) for b in wrong)
    noun = "block" if len(wrong) == 1 else "blocks"
    verb = "does" if len(wrong) == 1 else "do"
    raise FixBlocksOutOfRange(
        f"the {noun} {listed} {verb} not exist: these LoRAs have {count} blocks, numbered 0 to "
        f"{count - 1}. {_ADVICE_BLOCKS}"
    )


def _shape(prepared: PreparedMerge, lora: int, module: LoraModule) -> tuple[int, int]:
    tensors = prepared.loras[lora].entry.header.tensors
    return tensors[module.up_key].shape[0], tensors[module.down_key].shape[1]


def check_sizes(prepared: PreparedMerge) -> None:
    """Every module both LoRAs have must have the same (out, in): they must be the same model."""
    reference = {m.target.module: m for m in prepared.loras[REFERENCE].source.parsed.modules}
    for module in prepared.loras[FIXED].source.parsed.modules:
        other = reference.get(module.target.module)
        if other is None:
            continue
        mine, theirs = _shape(prepared, FIXED, module), _shape(prepared, REFERENCE, other)
        if mine != theirs:
            raise LoraSizesDiffer(
                message(
                    prepared.loras[FIXED].entry.header.path,
                    f"the module {short_text(module.target.module)} is {mine[0]} x {mine[1]} "
                    f"here and {theirs[0]} x {theirs[1]} in "
                    f"{str(prepared.loras[REFERENCE].entry.header.path)!r}, so the two LoRAs "
                    "were made for models of different sizes",
                    "Fix a LoRA only against one made for the same Anima model",
                )
            )


def check_ranks(prepared: PreparedMerge, pairs: Sequence[tuple[LoraModule, LoraModule]]) -> None:
    """Refuse a rank above `MAX_FIX_RANK` in the modules loaded to correct or measure a pair;
    `pairs` holds the module of the reference and that of the LoRA to fix of each one, read from
    the headers."""
    for reference, fixed in pairs:
        for lora, module in ((REFERENCE, reference), (FIXED, fixed)):
            if module.rank <= MAX_FIX_RANK:
                continue
            raise FixRankTooLarge(
                message(
                    prepared.loras[lora].entry.header.path,
                    f"the module {short_text(module.target.module)} has rank {module.rank}, above "
                    f"the {MAX_FIX_RANK} the fix accepts: finding its directions and measuring "
                    "the pair would take far too long and too much memory",
                    "Make this LoRA a smaller rank first (the lora-resize command), then fix again",
                )
            )
