"""Recognize the epoch files, however many (up to the 30 of an epoch comparison).

A LoRA merge takes at most `MAX_MERGE_LORAS` LoRAs (one letter each in its record), and an epoch
comparison takes more than that, so the files are recognized in groups of that size and put
together. Each file is recognized on its own; the generation they are read against is that of the
largest in its group, so a group that mixes generations would be read differently from another
one: that is harmless, because files of different generations are refused afterwards
(`core.compat_epochs_check`) before anything is measured.
"""

from collections.abc import Sequence

from anima_merger.core.lora_merge_prepare import PreparedMerge, prepare_merge
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry
from anima_merger.core.source_limits import MAX_MERGE_LORAS


def prepare_epochs(entries: Sequence[MergeEntry]) -> PreparedMerge:
    """The recognized epochs, in the order given; `entries` is not empty."""
    groups = [
        prepare_merge(LoraMergeRequest(tuple(entries[start : start + MAX_MERGE_LORAS])))
        for start in range(0, len(entries), MAX_MERGE_LORAS)
    ]
    return PreparedMerge(tuple(item for group in groups for item in group.loras), groups[0].profile)
