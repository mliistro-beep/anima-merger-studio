"""The text the `inspect` command prints, built as plain strings (no printing, no I/O).

Everything that comes from outside (file names, error messages, folder names) goes through
`safe_text` first: a crafted name must not be able to move the cursor, recolor the screen or
set the window title.

Sizes are shown in powers of 1000 (KB, MB, GB, like most Linux file managers and download
pages), with one decimal.
"""

import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from anima_merger.core.arch import find_variant, lora_generation
from anima_merger.core.inspect import CheckpointDetail, FileKind, FileReport, InspectResult
from anima_merger.core.inspect.kinds import (
    FEATURE_ADALN,
    FEATURE_EXTRA,
    FEATURE_TEXT_ENCODER,
    lora_features,
    unsupported_lora_group,
)
from anima_merger.core.inspect.scan import PICKLE_SUFFIXES
from anima_merger.core.turbo_sign import LORA_LIMIT, LORA_NATURE, has_turbo_word

_INDENT = "    "
_SIZE_BASE = 1000
_PERCENT = 100.0
_SIZE_UNITS = ("KB", "MB", "GB", "TB")
# controls, format characters (zero-width, text direction overrides, tags), line and paragraph
# separators
_ESCAPED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})
_BYTE_LIMIT = 0xFF
_BMP_LIMIT = 0xFFFF
_LORA_FEATURE_LABELS = {FEATURE_ADALN: "adaLN", FEATURE_EXTRA: "extra", FEATURE_TEXT_ENCODER: "TE"}


def _hex_escape(code: int) -> str:
    if code <= _BYTE_LIMIT:
        return f"\\x{code:02x}"
    return f"\\u{code:04x}" if code <= _BMP_LIMIT else f"\\U{code:08x}"


def _escape(char: str) -> str:
    category = unicodedata.category(char)
    if category in _ESCAPED_CATEGORIES or category == "Cs":
        # Cs: a byte that is not valid UTF-8 in a file name (surrogateescape)
        return _hex_escape(ord(char))
    return char


def safe_text(text: str) -> str:
    """`text` with control characters, invisible format characters (zero-width, text-direction
    overrides, tags), line separators and invalid bytes shown as `\\xNN` / `\\uNNNN` /
    `\\UNNNNNNNN`; everything else, accents, Japanese text and emoji included, unchanged.
    """
    return "".join(_escape(char) for char in text)


def format_size(size: int | None) -> str:
    """`999 B`, `56.0 MB`, `1.2 GB`; `-` when the size is not known."""
    if size is None:
        return "-"
    if size < _SIZE_BASE:
        return f"{size} B"
    value = float(size)
    for unit in _SIZE_UNITS:
        value /= _SIZE_BASE
        if round(value, 1) < _SIZE_BASE or unit == _SIZE_UNITS[-1]:
            return f"{value:.1f} {unit}"
    raise AssertionError("unreachable")  # pragma: no cover


def _range(low: float, high: float) -> str:
    return f"{low:g}" if low == high else f"{low:g}-{high:g}"


def describe(report: FileReport) -> str:
    """The short detail of a line: blocks and variant, LoRA format and flags, or the error type."""
    if report.lora is not None:
        lora = report.lora
        parts: list[str] = [lora.file_format]
        if lora.min_blocks is not None and lora.min_blocks != lora_generation().blocks:
            parts.append(f"at least {lora.min_blocks} blocks")
        parts += [
            f"rank {_range(lora.rank_min, lora.rank_max)}",
            f"scale {_range(lora.scale_min, lora.scale_max)}",
        ]
        features = lora_features(
            adaln=lora.has_adaln,
            text_encoder=lora.text_encoder_modules > 0,
            extra=lora.has_extra_modules,
        )
        return ", ".join(parts + [_LORA_FEATURE_LABELS[name] for name in features])
    if report.checkpoint is not None:
        return _describe_checkpoint(report, report.checkpoint)
    return report.error_type or ""


def _describe_checkpoint(report: FileReport, ckpt: CheckpointDetail) -> str:
    if report.group == unsupported_lora_group(ckpt.block_count):
        # a LoRA past every known generation has no block count; one in a known generation
        # that this version cannot use has the count of that generation
        return (
            "LoRA, more blocks than any known generation"
            if ckpt.block_count is None
            else f"LoRA, at least {ckpt.block_count} blocks"
        )
    text = f"{ckpt.block_count} blocks"
    return text if ckpt.variant is None else f"{text}, variant {ckpt.variant}"


def _variant_warning(report: FileReport) -> list[str]:
    """A warning for a checkpoint with a variant that needs more than the checkpoint itself."""
    ckpt = report.checkpoint
    variant = None if ckpt is None or ckpt.variant is None else find_variant(ckpt.variant)
    if variant is None or report.kind is not FileKind.CHECKPOINT:
        return []
    return [
        f"{_INDENT}warning: this checkpoint has the {variant.label}: {variant.requirements}. "
        "The connector is preserved as it is in the file and is never merged or remapped"
    ]


def _turbo_note(report: FileReport) -> list[str]:
    """A note for a LoRA whose file name has the word turbo (the name is the only sign here)."""
    if not has_turbo_word(report.path.name):
        return []
    return [
        f"{_INDENT}note: this looks like a Turbo LoRA, going by the word in its file name "
        f"(probable, not certain). {LORA_NATURE}. {LORA_LIMIT}"
    ]


def warning_lines(report: FileReport) -> list[str]:
    """Indented warnings: the variant of a checkpoint, or the alpha in the metadata of a LoRA."""
    lora = report.lora
    if lora is None:
        return _variant_warning(report)
    lines = _turbo_note(report)
    if lora.metadata_alpha_disagrees:
        scale = _range(lora.scale_min, lora.scale_max)
        lines.append(
            f"{_INDENT}warning: the metadata says alpha {lora.metadata_alpha:g}, but the file "
            f"applies scale {scale} (alpha / rank, read from its tensors; "
            "a file with no alpha tensors counts alpha as its rank). "
            "ComfyUI and Krita apply the second one, so the LoRA is as strong as that; "
            "tools that trust the metadata would show another value"
        )
    if lora.metadata_alpha_unreadable:
        lines.append(
            f"{_INDENT}warning: the alpha written in the metadata could not be read, so it "
            "was ignored; the strength comes from the tensors"
        )
    return lines


def report_lines(reports: Sequence[FileReport]) -> list[str]:
    """One aligned line per file: group, size, detail, path; then its message and warnings."""
    groups = [report.group for report in reports]
    sizes = [format_size(report.size_bytes) for report in reports]
    details = [describe(report) for report in reports]
    group_width = max(map(len, groups), default=0)
    size_width = max(map(len, sizes), default=0)
    detail_width = max(map(len, details), default=0)
    lines: list[str] = []
    for report, group, size, detail in zip(reports, groups, sizes, details, strict=True):
        path = safe_text(str(report.path))
        lines.append(
            f"{group:<{group_width}}  {size:>{size_width}}  {detail:<{detail_width}}  {path}"
        )
        if report.message:  # only files with a problem have one
            lines.append(_INDENT + safe_text(report.message))
        lines += warning_lines(report)
    return lines


def _table(rows: Sequence[tuple[str, ...]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))] if rows else []
    return [
        "  "
        + "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]


def _kind_rows(result: InspectResult) -> list[tuple[str, ...]]:
    counts: Counter[FileKind] = Counter()
    sizes: Counter[FileKind] = Counter()
    for report in result.reports:
        counts[report.kind] += 1
        sizes[report.kind] += report.size_bytes or 0
    return [(str(k), str(counts[k]), format_size(sizes[k])) for k in FileKind if counts[k]]


def format_summary(result: InspectResult, csv_path: Path | None) -> list[str]:
    """Counts by group and by kind, then what the scan left out, then the CSV path if written."""
    total = len(result.reports)
    if total == 0:
        lines = ["Summary: no .safetensors files were found in the given paths."]
    else:
        lines = [f"Summary: {total} file{'' if total == 1 else 's'} inspected", "By group:"]
        lines += _table([(group, str(n)) for group, n in result.counts_by_group().items()])
        lines.append("By kind:")
        lines += _table(_kind_rows(result))
    lines += _left_out_lines(result)
    if csv_path is not None:
        lines.append(f"CSV written: {safe_text(str(csv_path))}")
    return lines


def _left_out_lines(result: InspectResult) -> list[str]:
    return left_out_lines(result.skipped_links, result.ignored, result.unreadable_folders)


def left_out_lines(
    skipped_links: Sequence[Path], ignored: Sequence[Path], unreadable_folders: Sequence[Path]
) -> list[str]:
    """What a scan left out, in plain words: links, pickle files and unreadable folders."""
    lines = []
    if skipped_links:
        lines.append(
            f"Skipped links: {len(skipped_links)} (links to folders are not followed, "
            "and links to missing files cannot be inspected)"
        )
    if ignored:
        extensions = ", ".join(PICKLE_SUFFIXES)
        lines.append(
            f"Ignored pickle files: {len(ignored)} ({extensions} files are never opened, "
            "for safety; use the .safetensors version of the model)"
        )
    if unreadable_folders:
        lines.append(
            f"Folders that could not be read: {len(unreadable_folders)} "
            "(files inside them were not inspected; check their permissions):"
        )
        lines += [f"  {safe_text(str(folder))}" for folder in unreadable_folders]
    return lines


def percent(share: float, digits: int = 1) -> str:
    """A share (0 to 1) as a percentage with `digits` decimals: `6.9%`."""
    return f"{share * _PERCENT:.{digits}f}%"
