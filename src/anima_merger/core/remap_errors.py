"""Typed errors of the remap operations (generations, prefixes, merge key maps).

Every message says what is wrong and what the user can do about it. Going to fewer blocks and
unknown block counts are the errors of `core.arch` (CannotRemapDown, UnknownBlockCount).
"""

from anima_merger.core.errors import AnimaMergerError


class RemapError(AnimaMergerError):
    """Base of the errors raised when a file cannot be remapped or renamed."""


class NothingToRemap(RemapError):
    """The target is the generation or prefix the file already has."""


class InvalidSourceGeneration(RemapError):
    """The source generation given for a LoRA is unknown, or too small for its blocks."""


class LoraNotRemappable(RemapError):
    """The file is not a plain Anima LoRA this version can read (the message says why)."""


class UnknownPrefix(RemapError):
    """A checkpoint prefix that is not one of the two the app writes."""


class CheckpointRemapNotSupported(RemapError):
    """A checkpoint alone cannot be remapped to more blocks."""


class KeyCollision(RemapError):
    """Two tensors of the source would get the same name in the output."""


class UnknownNewBlocksMode(RemapError):
    """A way of filling the new blocks of a merge that the app does not have."""
