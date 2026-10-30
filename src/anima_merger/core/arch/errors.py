"""Typed errors of the architecture profiles.

Every message names the file (escaped with repr, like core/io.py), says what is wrong and what
the user can do about it. Keys and values read from the file are shortened before they are
echoed, so a message stays small whatever the file contains.
"""

from collections.abc import Sequence
from pathlib import Path

# The helper that bounds every value echoed from a file, shared with core/io.py.
from anima_merger.core.io import short_text

_SHOWN_ITEMS = 3


class ArchitectureError(ValueError):
    """Base of the errors raised when a file does not fit an Anima architecture profile."""


class NotAnimaModel(ArchitectureError):
    """The file has no Anima marker key: it is another model (Flux, SDXL, plain Cosmos...)."""


class LoraNotCheckpoint(ArchitectureError):
    """A LoRA was given where a checkpoint is needed."""


class MixedPrefixes(ArchitectureError):
    """The keys of the file do not all share the one prefix of the checkpoint."""


class IncompleteModel(ArchitectureError):
    """Tensors are missing, or present that the Anima layout does not have."""


class InconsistentShapes(ArchitectureError):
    """Some tensors have shapes that the rest of the file does not allow."""


class UnsupportedGeneration(ArchitectureError):
    """An Anima file of a generation (block count) this version cannot work with yet."""

    def __init__(
        self,
        message: str,
        *,
        block_count: int,
        generation: str | None,
        variant: str | None = None,
    ) -> None:
        super().__init__(message)
        self.block_count = block_count
        self.generation = generation  # profile name, None when the block count is unknown
        self.variant = variant  # variant name when the file has one (Semantic Connector...)


def message(path: Path, problem: str, advice: str) -> str:
    """`'path': problem. advice` with the path escaped like in core/io.py."""
    return f"{str(path)!r}: {problem}. {advice}"


def count_phrase(noun: str, keys: Sequence[str]) -> str:
    """`3 noun (for example 'a', 'b', 'c')`: the count, and at most a few keys, shortened."""
    shown = ", ".join(short_text(key) for key in keys[:_SHOWN_ITEMS])
    return f"{len(keys)} {noun} (for example {shown})"
