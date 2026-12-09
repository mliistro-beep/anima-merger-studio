"""What the user is told about a LoRA remapped to a larger generation (plain words)."""

from anima_merger.core.arch import generation_containing_block
from anima_merger.core.remap_stamp import RemapStamp
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

UNREADABLE_STAMP = (
    "The file had a remap stamp of this app that was unreadable (it is damaged or was edited): "
    "it was replaced by a new one, so the generation the LoRA was first made for is taken from "
    "its blocks"
)


def assumed_source(blocks: int) -> str:
    """The file cannot say which generation it was made for: the minimum was used."""
    return (
        f"The source generation was taken to be the smallest one that holds the blocks of this "
        f"LoRA, {blocks} blocks, because the file does not say which generation it was made "
        "for. If it was made for a larger one, remap it again from the original file and give "
        "that source generation: with the wrong one the blocks land in the wrong places (the "
        "mapping between generations is certain, which generation this LoRA was made for is "
        "to verify)"
    )


def reach_finding(highest_block: int | None, target_blocks: int) -> Finding | None:
    """A warning when the file written will not look like a LoRA of the target generation."""
    if highest_block is None:
        return warning(
            Code.REMAP_NO_BLOCKS,
            "This LoRA has no module in the main blocks, so no block moved: only the metadata "
            "changed. It is a LoRA of the smallest generation for any reader of the file "
            "(certain, it is how the file reads)",
        )
    seen = generation_containing_block(highest_block)
    if seen is None or seen.blocks == target_blocks:
        return None
    return warning(
        Code.REMAP_LOOKS_SMALLER,
        f"After the remap this LoRA only touches blocks up to {highest_block}, which a "
        f"model with {seen.blocks} blocks has too, so a tool that reads only the file will take "
        f"it for a LoRA of {seen.blocks} blocks (the generation of a LoRA is only a lower bound, "
        f"a limit of the format; certain, it is how the file reads). It is mapped for "
        f"{target_blocks} blocks; how well it works on such a model is to verify on Anima",
        Reliability.TO_VERIFY,
    )


def stamp_decided(stamp: RemapStamp) -> str:
    """The source came from the stamp of the file."""
    return (
        f"Source taken from the remap stamp in this file ({stamp.from_blocks} -> "
        f"{stamp.to_blocks}). The stamp is written by this app but is plain metadata that anyone "
        "can edit (to verify): if the file was edited or the stamp is wrong, give the source "
        "generation yourself"
    )


def stamp_disagrees(given: int, stamp: RemapStamp) -> str:
    """The caller's source wins over a different stamp."""
    return (
        f"The source generation you gave ({given} blocks) disagrees with the remap stamp in this "
        f"file ({stamp.from_blocks} -> {stamp.to_blocks}); the one you gave was used and the "
        "stamp was replaced. Check which generation the LoRA was really made for: the mapping "
        "between generations is certain, the generation of this LoRA is to verify"
    )


def nothing_to_do_by_stamp(stamp: RemapStamp) -> str:
    """Why a remap does nothing when the stamp decided the source."""
    return (
        f"the remap stamp in this file says it was already remapped to {stamp.to_blocks} blocks "
        f"({stamp.from_blocks} -> {stamp.to_blocks}), and that is why there is nothing to do"
    )


def first_source_assumed(stamp: RemapStamp) -> str:
    """The stamp records that the first generation was only a guess."""
    return (
        f"The first source generation of this LoRA ({stamp.from_blocks} blocks) was only assumed "
        "when it was first remapped (the minimum that held its blocks), and it still is: it was "
        "never confirmed. If you know which generation the LoRA was made for, remap "
        "the original file again and give that source generation"
    )
