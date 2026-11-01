"""Typed errors of the architecture profiles.

The messages are built with the helpers of core/messages.py: they name the file, say what is
wrong and what the user can do about it, and shorten what they echo from the file.
"""

from anima_merger.core.errors import AnimaMergerError


class ArchitectureError(AnimaMergerError):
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


class ManifestError(ArchitectureError):
    """Base of the errors about the block manifests between Anima generations."""


class InvalidManifest(ManifestError):
    """A manifest data file of the app is damaged or inconsistent."""


class CannotRemapDown(ManifestError):
    """A file made for more blocks was asked to become a generation with fewer blocks."""


class UnknownBlockCount(ManifestError):
    """A block count that is not one of the known Anima generations."""
