"""The rows of the CSV export of an inspection: one row per inspected file, fixed columns.

Columns, in this order (stable, English snake_case):

    path, kind, group, size_bytes, tensor_count        every file
    lora_format, dit_modules, text_encoder_modules,
    rank_min, rank_max, scale_min, scale_max,
    has_adaln, has_extra_modules, metadata_alpha,
    metadata_alpha_unreadable,
    metadata_alpha_disagrees                           plain LoRAs that fit Anima
    block_count, generation, variant, prefix, dtypes   Anima checkpoints only; empty for every
                                                       LoRA (the generation of a LoRA is only
                                                       a lower bound, so it is not exported)
    error_type, message                                files with a problem

A value that does not apply, or is None, is an empty cell. Booleans are `true` / `false`, the
dtypes are joined with a space, floats are the shortest text that reads back exactly with a dot
as decimal separator (no locale, no thousands separators).

Only inspected files are rows. Pickle-based files that were ignored, links that were skipped and
folders that could not be listed are not rows: the command summary shows them.

Text that comes from outside (file names, messages) is neutralized against spreadsheet formula
injection: a cell starting with `=`, `+`, `-`, `@`, tab or carriage return gets a leading `'`
(OWASP guidance). Numbers produced here are never touched. A file name that is not valid UTF-8
reaches Python with lone surrogates; they are written as `\\xNN` (the byte: `bad\\xff.safetensors`)
or `\\uNNNN`, so the file can always be encoded.
"""

from anima_merger.core.escape import escape_surrogates
from anima_merger.core.inspect.report import FileReport, InspectResult

CSV_COLUMNS: tuple[str, ...] = (
    "path",
    "kind",
    "group",
    "size_bytes",
    "tensor_count",
    "lora_format",
    "dit_modules",
    "text_encoder_modules",
    "rank_min",
    "rank_max",
    "scale_min",
    "scale_max",
    "has_adaln",
    "has_extra_modules",
    "metadata_alpha",
    "metadata_alpha_unreadable",
    "metadata_alpha_disagrees",
    "block_count",
    "generation",
    "variant",
    "prefix",
    "dtypes",
    "error_type",
    "message",
)

_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
_LORA_CELLS = 12
_CHECKPOINT_CELLS = 5
_NO_CELLS = ("",)


def _text(value: str | None) -> str:
    """Outside text as a cell: empty for None, with a leading quote if it could be a formula."""
    if value is None:
        return ""
    value = escape_surrogates(value)
    return "'" + value if value.startswith(_FORMULA_STARTS) else value


def _number(value: float | None) -> str:
    return "" if value is None else repr(value)


def _flag(value: bool) -> str:
    return "true" if value else "false"


def _lora_cells(report: FileReport) -> tuple[str, ...]:
    lora = report.lora
    if lora is None:
        return _NO_CELLS * _LORA_CELLS
    return (
        lora.file_format,
        str(lora.dit_modules),
        str(lora.text_encoder_modules),
        str(lora.rank_min),
        str(lora.rank_max),
        _number(lora.scale_min),
        _number(lora.scale_max),
        _flag(lora.has_adaln),
        _flag(lora.has_extra_modules),
        _number(lora.metadata_alpha),
        _flag(lora.metadata_alpha_unreadable),
        _flag(lora.metadata_alpha_disagrees),
    )


def _checkpoint_cells(report: FileReport) -> tuple[str, ...]:
    ckpt = report.checkpoint
    if ckpt is None:
        return _NO_CELLS * _CHECKPOINT_CELLS
    return (
        "" if ckpt.block_count is None else str(ckpt.block_count),
        _text(ckpt.generation),
        _text(ckpt.variant),
        _text(ckpt.prefix),
        _text(" ".join(ckpt.dtypes)),
    )


def _row(report: FileReport) -> tuple[str, ...]:
    return (
        _text(str(report.path)),
        str(report.kind),
        _text(report.group),
        "" if report.size_bytes is None else str(report.size_bytes),
        "" if report.tensor_count is None else str(report.tensor_count),
        *_lora_cells(report),
        *_checkpoint_cells(report),
        _text(report.error_type),
        _text(report.message),
    )


def csv_rows(result: InspectResult) -> tuple[tuple[str, ...], ...]:
    """The header row, then one row per report in the order of the result."""
    return (CSV_COLUMNS, *(_row(report) for report in result.reports))
