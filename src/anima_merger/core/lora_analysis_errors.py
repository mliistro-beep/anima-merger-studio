"""Typed errors of the LoRA analysis. Problems found INSIDE a readable LoRA are results, not
errors; this one is for a file that cannot be analyzed as an Anima LoRA at all."""

from anima_merger.core.errors import AnimaMergerError


class LoraNotAnalyzable(AnimaMergerError):
    """The file is not an Anima LoRA this version can analyze: a checkpoint or a LoRA of another
    model, one with modules past the supported generations, or a damaged one (the message says
    which, and what to do; the cause is the error of the LoRA reader)."""


class CheckpointNotLora(LoraNotAnalyzable):
    """The file is an Anima checkpoint, not a LoRA: the caller can analyze it as a checkpoint."""
