"""Typed errors of the block map. Messages say what is wrong and what the user can do."""


class BlockMapError(ValueError):
    """Base of the errors raised when a block map cannot be computed or is inconsistent."""


class InvalidFactors(BlockMapError):
    """The down/up matrices of a LoRA module do not fit together (shape, rank or scale)."""
