"""Typed errors of extracting a LoRA from two checkpoints. Every message says what to do."""

from anima_merger.core.errors import AnimaMergerError


class LoraExtractError(AnimaMergerError):
    """Base of the errors raised when a LoRA extraction cannot be set up."""


class InvalidLoraExtractRequest(LoraExtractError):
    """The request is not valid (a rank rule, a group of modules, an option)."""


class RuleNeedsWholeSpectrum(InvalidLoraExtractRequest):
    """The rank rule needs every singular value of a module, which the extraction never has."""


class ExtractGenerationsDiffer(LoraExtractError):
    """The two checkpoints are of different generations (block counts)."""


class ExtractShapesDiffer(LoraExtractError):
    """The two checkpoints have tensors of other shapes: they are not the same model size."""


class NothingToExtract(LoraExtractError):
    """No module has a difference: every chosen weight is the same in both checkpoints."""


class RankChangedBetweenPasses(LoraExtractError):
    """The second pass gave other numbers than the first (an internal check)."""


class UnsupportedWeightType(LoraExtractError):
    """The weights of the tuned checkpoint are stored in a type the LoRA cannot be written in."""
