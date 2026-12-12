"""The Analysis page's work, off the window's thread (no Qt): analyze one file, compare two
checkpoints, and save the result as JSON or CSV.

The core is called directly, as decided in M4.0 for quick reads (the analysis is a read: it writes
nothing). What a file is follows `cli_analyze`: the header says whether to try it as a LoRA or as
a checkpoint first, and when the analysis disagrees with the header the analysis wins. The report
is the text of the command (`analysis_lines`, `lora_lines`, `comparison_lines`), in English as
the other texts of the core and the command are for now; the heat map is built here and its words
are translated (`heatmap`). An error of the core is raised as it is (an `AnimaMergerError` whose
message says what to do), `Cancelled` when the user stopped the read.

`AnalysisResult` keeps the analysis itself, so `save_json` and `save_csv` write it with the
functions of the command and never read the files again. Each destination is checked first: a new
file with the right ending, in an existing folder, never overwritten.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from anima_merger.cli_analyze_format import analysis_lines, not_checkpoint_text
from anima_merger.cli_analyze_lora import module_rows
from anima_merger.cli_analyze_lora_format import lora_lines
from anima_merger.cli_compare_format import comparison_lines
from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_compare import compare_checkpoints
from anima_merger.core.analyze_compare_types import Comparison
from anima_merger.core.analyze_export import (
    analysis_document,
    check_csv_destination,
    check_json_destination,
    comparison_document,
    write_analysis_csv,
    write_comparison_csv,
    write_csv,
    write_json,
)
from anima_merger.core.analyze_types import CheckpointAnalysis
from anima_merger.core.arch import LoraNotCheckpoint, NotAnimaModel
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect import FileKind, FileReport, classify_header
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_errors import CheckpointNotLora
from anima_merger.core.lora_analysis_export import lora_analysis_document
from anima_merger.core.lora_analysis_types import MODULE_COLUMNS, LoraAnalysis
from anima_merger.heatmap import (
    heatmap_from_checkpoint,
    heatmap_from_comparison,
    heatmap_from_lora,
)
from anima_merger.heatmap.errors import InvalidHeatmapData, NothingToMap
from anima_merger.heatmap.model import Heatmap
from anima_merger.i18n import t

type Kind = Literal["checkpoint", "lora", "comparison"]
type Analysis = CheckpointAnalysis | LoraAnalysis | Comparison

_LORA_KINDS = (FileKind.LORA, FileKind.LORA_REJECTED)


class AnalysisRefused(AnimaMergerError):
    """The file cannot be analyzed at all (not an Anima checkpoint or LoRA, or an option that
    does not fit it); the message says what it is and what to do."""


@dataclass(frozen=True)
class AnalysisResult:
    kind: Kind
    analysis: Analysis
    lines: tuple[str, ...]  # the report of the command, in English
    heatmap: Heatmap | None
    no_map: str  # why there is no map ("" when there is one)
    problem: str  # an error the report holds (a rejected checkpoint), "" when none


def _map[A](build: Callable[[A], Heatmap], analysis: A) -> tuple[Heatmap | None, str]:
    """The map of `analysis`, or None and the reason in words when there is none."""
    try:
        return build(analysis), ""
    except (NothingToMap, InvalidHeatmapData) as problem:
        return None, str(problem)


def _checkpoint(
    header: SafetensorsHeader,
    *,
    header_only: bool,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> AnalysisResult:
    analysis = analyze_checkpoint(
        header, read_weights=not header_only, progress=progress, cancel=cancel
    )
    heatmap, no_map = _map(heatmap_from_checkpoint, analysis)
    rejection = analysis.rejection
    return AnalysisResult(
        "checkpoint",
        analysis,
        tuple(analysis_lines(analysis, weights_read=not header_only)),
        heatmap,
        no_map,
        "" if rejection is None else rejection.message,
    )


def _lora(
    header: SafetensorsHeader,
    *,
    header_only: bool,
    source_blocks: int | None,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> AnalysisResult:
    analysis = analyze_lora(
        header,
        source_blocks=source_blocks,
        read_weights=not header_only,
        progress=progress,
        cancel=cancel,
    )
    heatmap, no_map = _map(heatmap_from_lora, analysis)
    lines = tuple(lora_lines(analysis, weights_read=not header_only))
    return AnalysisResult("lora", analysis, lines, heatmap, no_map, "")


def _is_checkpoint_report(report: FileReport) -> bool:
    """As in `cli_analyze`: a usable or broken Anima checkpoint, or one of a generation this
    version does not support (a LoRA past the last generation shares that kind)."""
    if report.kind in (FileKind.CHECKPOINT, FileKind.CHECKPOINT_REJECTED):
        return True
    return report.kind is FileKind.UNSUPPORTED_GENERATION and not report.group.startswith(
        "unsupported-lora"
    )


def _source_blocks_refused(path: Path) -> AnalysisRefused:
    return AnalysisRefused(
        t(
            "{name} is an Anima checkpoint, and the generation a LoRA was made for applies to "
            "LoRAs only. Set Made for back to Automatic (in Advanced mode).",
            name=path.name,
        )
    )


def analyze_file(
    path_text: str,
    *,
    header_only: bool = False,
    source_blocks: int | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> AnalysisResult:
    """Analyze the checkpoint or LoRA at `path_text`; see the module text."""
    header = read_header(Path(path_text))
    report = classify_header(header)
    if source_blocks is not None and _is_checkpoint_report(report):
        raise _source_blocks_refused(header.path)

    def as_lora() -> AnalysisResult | None:
        try:
            return _lora(
                header,
                header_only=header_only,
                source_blocks=source_blocks,
                progress=progress,
                cancel=cancel,
            )
        except CheckpointNotLora:
            return None

    def as_checkpoint() -> AnalysisResult | None:
        if source_blocks is not None:
            return None  # the option is for a LoRA: the file is not analyzed as a checkpoint
        try:
            return _checkpoint(header, header_only=header_only, progress=progress, cancel=cancel)
        except LoraNotCheckpoint:
            return None
        except NotAnimaModel:
            raise AnalysisRefused(not_checkpoint_text(str(header.path), report)) from None

    first, second = (
        (as_lora, as_checkpoint) if report.kind in _LORA_KINDS else (as_checkpoint, as_lora)
    )
    result = first() or second()
    if result is None:
        if source_blocks is not None:
            raise _source_blocks_refused(header.path)
        raise AnalysisRefused(not_checkpoint_text(str(header.path), report))
    return result


def compare_files(
    a_text: str,
    b_text: str,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> AnalysisResult:
    """Compare the checkpoints at `a_text` and `b_text`, block by block."""
    comparison = compare_checkpoints(
        read_header(Path(a_text)), read_header(Path(b_text)), progress=progress, cancel=cancel
    )
    heatmap, no_map = _map(heatmap_from_comparison, comparison)
    lines = tuple(comparison_lines(comparison))
    return AnalysisResult("comparison", comparison, lines, heatmap, no_map, "")


def save_json(result: AnalysisResult, dest_text: str) -> Path:
    """Write `result` as the JSON document of the command to a new `.json` file."""
    dest = check_json_destination(Path(dest_text))
    analysis = result.analysis
    if isinstance(analysis, CheckpointAnalysis):
        return write_json(analysis_document(analysis), dest)
    if isinstance(analysis, LoraAnalysis):
        return write_json(lora_analysis_document(analysis), dest)
    return write_json(comparison_document(analysis), dest)


def save_csv(result: AnalysisResult, dest_text: str) -> Path:
    """Write `result` as the CSV table of the command to a new `.csv` file."""
    dest = check_csv_destination(Path(dest_text))
    analysis = result.analysis
    if isinstance(analysis, CheckpointAnalysis):
        return write_analysis_csv(analysis, dest)
    if isinstance(analysis, LoraAnalysis):
        return write_csv(MODULE_COLUMNS, module_rows(analysis), dest)
    return write_comparison_csv(analysis, dest)
