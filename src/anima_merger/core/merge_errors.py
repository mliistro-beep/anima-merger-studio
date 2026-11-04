"""Typed errors of the checkpoint merge. Every message says what is wrong and what to do."""

from anima_merger.core.errors import AnimaMergerError


class MergeError(AnimaMergerError):
    """Base of the errors raised when a merge cannot be set up or run."""


class InvalidMergeRequest(MergeError):
    """The request does not fit the method (the number of models, a value of an option)."""


class StoredDtypeNotSupported(MergeError):
    """A tensor of model A is stored in a type the merge cannot write back."""
