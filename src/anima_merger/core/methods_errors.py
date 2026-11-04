"""Typed errors of the merge methods (core/methods.py).

Every message says what is wrong and what the user can do about it.
"""

from anima_merger.core.errors import AnimaMergerError


class MethodError(AnimaMergerError):
    """Base of the errors raised by the merge methods."""


class ShapeMismatch(MethodError):
    """Tensors that must have the same shape do not (safety checks normally catch this first)."""


class InvalidMethodWeight(MethodError):
    """A weight that is not a finite number."""


class NonFiniteResult(MethodError):
    """A NaN or infinity where a finite number is needed: in a source, or in a result."""


def non_finite_message(what: str) -> str:
    """The text of a `NonFiniteResult`: what is not finite, and the two usual causes."""
    return (
        f"{what} has NaN or infinite values. Either a source is a damaged source (run the "
        "safety check on it, or use another file) or the weight is too large for the values "
        "(use a smaller weight)."
    )


class TooFewModels(MethodError):
    """A method that needs more models than it was given."""


class EmptySimilarities(MethodError):
    """A cosine range was asked for with no similarity values at all."""


class UnknownMethod(MethodError):
    """A method name that does not exist."""


class InvalidTrim(MethodError):
    """A trim fraction for the cosine range that is not in [0, 0.5)."""
