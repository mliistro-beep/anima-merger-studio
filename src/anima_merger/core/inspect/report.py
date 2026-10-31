"""What the inspector returns: one immutable report per file and the result of a whole run."""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from anima_merger.core.inspect.kinds import FileKind
from anima_merger.core.lora_format import LoraFileFormat


@dataclass(frozen=True)
class CheckpointDetail:
    """What the header says about an Anima checkpoint (usable or not yet supported).

    For a LoRA of a larger generation (kind unsupported_generation) it holds the smallest known
    generation that has the highest block the LoRA touches.
    """

    block_count: int | None  # None for a LoRA that goes beyond every known generation
    generation: str | None  # profile name, e.g. "anima-2b"; None for an unknown block count
    variant: str | None  # e.g. "semantic-connector"
    prefix: str | None  # "net." or "model.diffusion_model."; None when not worked out
    dtypes: tuple[str, ...]  # sorted set of the dtypes in the file


@dataclass(frozen=True)
class LoraDetail:
    """What a plain LoRA that fits Anima looks like."""

    file_format: LoraFileFormat
    dit_modules: int
    text_encoder_modules: int
    rank_min: int  # over all modules, text encoder included
    rank_max: int
    scale_min: float  # alpha / rank, the factor the update is multiplied by
    scale_max: float
    has_adaln: bool
    has_extra_modules: bool  # llm_adapter, embedders or final_layer modules
    metadata_alpha: float | None  # ss_network_alpha written by the training tool
    metadata_alpha_unreadable: bool
    metadata_alpha_disagrees: bool  # the metadata alpha differs from the one applied


@dataclass(frozen=True)
class FileReport:
    """The verdict on one file. Failures keep the error class name and its full message."""

    path: Path  # absolute, links not resolved
    size_bytes: int | None  # None when the file could not even be examined
    tensor_count: int | None  # None when the header could not be read
    kind: FileKind
    group: str
    error_type: str | None = None
    message: str | None = None
    checkpoint: CheckpointDetail | None = None
    lora: LoraDetail | None = None


ReportFn = Callable[[FileReport], None]  # called with each report as soon as it is made


@dataclass(frozen=True)
class InspectResult:
    """Reports in path order, plus what the scan left out and why."""

    reports: tuple[FileReport, ...]
    skipped_links: tuple[Path, ...]  # folder links not followed (loops) and broken file links
    ignored: tuple[Path, ...]  # pickle-based model files: never opened
    unreadable_folders: tuple[Path, ...]  # folders that could not be listed

    def counts_by_group(self) -> Mapping[str, int]:
        """How many files are in each group, in group order (read-only)."""
        counts = Counter(report.group for report in self.reports)
        return MappingProxyType(dict(sorted(counts.items())))
