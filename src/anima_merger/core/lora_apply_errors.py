"""Typed errors of baking LoRAs into a checkpoint. Every message says what to do."""

from anima_merger.core.errors import AnimaMergerError


class BakeError(AnimaMergerError):
    """Base of the errors raised when a bake cannot be set up."""


class InvalidBakeRequest(BakeError):
    """The request is not valid (a strength, the number of LoRAs, a generation)."""


class LoraNotUsable(BakeError):
    """A file given as a LoRA is not an Anima LoRA this version can apply."""
