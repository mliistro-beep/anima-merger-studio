"""The expected failures of `generate`: each message says what is wrong and what to do."""

from anima_merger.core.errors import AnimaMergerError


class PreviewNotReady(AnimaMergerError):
    """The runtime, a model file or something else the image needs is not there yet."""


class LoraRefused(AnimaMergerError):
    """A LoRA cannot be used with this checkpoint."""


class GenerationFailed(AnimaMergerError):
    """The generation script ended without making the image."""
