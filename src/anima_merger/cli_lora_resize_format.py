"""The text of the `lora-resize` command and the rows of its CSV.

Plain strings only (no printing, no I/O). Everything that comes from a file or from the user goes
through `safe_text`, and the echo shows every resolved value in the form the user can type back.
Imports the core result types, so it is imported only when the command runs.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from anima_merger.cli_format import format_size, safe_text
from anima_merger.cli_lora_merge_format import (
    generation_text,
    lora_ranks,
    spread_words,
)
from anima_merger.cli_op_format import written_line
from anima_merger.core.escape import csv_text_cell
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.lora_resize_request import LoraResizeRequest
from anima_merger.core.lora_resize_result import (
    LoraResizeCheck,
    LoraResizeResult,
    RankSpread,
    ResizeModule,
    ResizeSummary,
)

CSV_COLUMNS = ("module", "part", "old_rank", "new_rank", "energy_kept")
type CsvOutcome = Literal["none", "written", "failed"]
ENERGY_DIGITS = 6  # as the recipe rounds the energy it stores
_KEPT = "keep (the type the factors of the LoRA are stored in)"


def spread_text(spread: RankSpread) -> str:
    """`min 2, median 3.5, max 8`."""
    return spread_words(spread.min, spread.median, spread.max)


def csv_rows(modules: Sequence[ResizeModule]) -> list[list[str]]:
    """One row per module; `energy_kept` is the share from 0 to 1, empty when not known."""
    return [
        [
            csv_text_cell(item.module),
            "te" if item.text_encoder else "dit",
            str(item.old_rank),
            str(item.new_rank),
            "" if item.energy_share is None else repr(round(item.energy_share, ENERGY_DIGITS)),
        ]
        for item in modules
    ]


def understood_lines(request: LoraResizeRequest, prepared: PreparedMerge, dest: Path) -> list[str]:
    """What the command understood: the LoRA, the rule, the options and the destination."""
    (item,) = prepared.loras
    precision = _KEPT if request.precision is None else request.precision.value
    return [
        f"LoRA resize: {safe_text(request.header.path.name)}",
        f"  Generation: {generation_text(item, prepared.target_blocks)}",
        f"  Ranks of its modules: {lora_ranks(item)}",
        f"  Rule: {request.rule.describe()}",
        "  Text encoder part: "
        + ("included" if request.include_text_encoder else "left out (--no-te)"),
        f"  Metadata: {request.metadata.value}",
        f"  Format: {request.file_format}",
        f"  Precision: {precision}",
        f"  Hash of the source: {'yes' if request.hash_sources else 'no (--no-hash)'}",
        f"  Output: {safe_text(str(dest))}",
    ]


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def check_summary(errors: int, warnings: int, *, csv: CsvOutcome) -> str:
    """The last line of `--check`; `csv` says what became of the table (if one was asked for)."""
    found = f"{_plural(errors, 'error')} and {_plural(warnings, 'warning')}"
    if errors:
        return f"Check failed: {found}. The LoRA resize would not start. Nothing was created."
    if csv == "written":
        return f"Check passed: {found}. No LoRA was created (the CSV was written)."
    if csv == "failed":
        return f"Check passed: {found}, but the CSV could not be written. Nothing was created."
    return f"Check passed: {found}. Nothing was created."


def _energy_lines(summary: ResizeSummary) -> list[str]:
    if summary.energy_share is None:
        return []
    return [
        f"Energy kept: {summary.energy_share:.1%} overall (the share of the squared size of the "
        "update that the rank holds; the measure is certo, what the loss does to the images is "
        "da verificare su Anima).",
        "Modules that keep the least energy:",
        *(
            f"  {safe_text(item.module)}  {(item.energy_share or 0.0):.1%}"
            for item in summary.weakest
        ),
    ]


def _number_lines(summary: ResizeSummary) -> list[str]:
    stats = summary.stats
    after = summary.size_after
    return [
        f"Modules: {stats.modules - stats.text_encoder_modules} of the transformer, "
        f"{stats.text_encoder_modules} of the text encoder",
        f"Ranks before: {spread_text(summary.rank_before)}",
        f"Ranks after: {spread_text(summary.rank_after)}",
        f"Size: {format_size(summary.size_before)} -> {format_size(after)} "
        f"({after / max(summary.size_before, 1):.1%} of the original)",
        *_energy_lines(summary),
    ]


def check_lines(check: LoraResizeCheck) -> list[str]:
    """The numbers a resize would give, as read by `--check`."""
    return _number_lines(check.summary)


def result_lines(result: LoraResizeResult, size: int | None, *, warned: bool) -> list[str]:
    """The end of a resize: the file, the numbers and where the recipe is."""
    lines = [written_line(result.path, size), *_number_lines(result.summary)]
    if result.text_encoder_unverified:
        lines.append(
            f"Text encoder modules written: {result.text_encoder_unverified}. No loader was "
            "verified to apply them for Anima (da verificare su Anima)."
        )
    lines.append("The recipe is saved inside the file: see it with 'anima-merger recipe FILE'.")
    if warned:
        lines.append("See the warnings above for what is unverified.")
    return lines
