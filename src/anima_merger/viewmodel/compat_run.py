"""The Compatibility page's work, off the window's thread (no Qt): check the LoRAs used together,
make the maps of each pair, give the rows a suggestion sends to the Merge LoRA page, and save the
result as JSON or CSV.

The core is called directly, as decided in M4.0 for reads (the check writes nothing). The inputs
are read as `compat` reads them (`cli_lora_entries`): the headers first, then the block weights of
each row against the generation the LoRAs end in. The report is the text of the command
(`compat_lines`), in English as the other texts of the core are for now; the maps and the names of
the lights are translated. An error of the core is raised as it is (its message says what to do,
and names the position of the LoRA), `Cancelled` when the user stopped the check.

`CompatResult` keeps the report and the rows that were measured, so `merge_rows` builds the rows
for the Merge LoRA page from them, and `save_json` and `save_csv` never read the files again.
"""

import os
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.cli_compat_blocks import worst_pair
from anima_merger.cli_compat_csv import COMPAT_COLUMNS, compat_rows
from anima_merger.cli_compat_format import compat_lines
from anima_merger.cli_lora_entries import base_header, read_entry, weighted_entry
from anima_merger.cli_lora_groups import LoraGroup
from anima_merger.core.analyze_export import (
    check_csv_destination,
    check_json_destination,
    write_csv,
    write_json,
)
from anima_merger.core.compat import check_compatibility
from anima_merger.core.compat_export import compat_document
from anima_merger.core.compat_request import CompatRequest
from anima_merger.core.compat_types import CompatReport, Light, PairResult, Suggestion
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.lora_merge_request import LoraMergeRequest
from anima_merger.heatmap import heatmaps_from_pair
from anima_merger.heatmap.errors import InvalidHeatmapData
from anima_merger.heatmap.model import Heatmap
from anima_merger.i18n import N_, t
from anima_merger.viewmodel.bake_form import (
    BakeLoraRow,
    parse_source_blocks,
    parse_strength,
    weights_is_default,
)

_LIGHT_WORDS = {
    Light.GREEN: N_("green"),
    Light.YELLOW: N_("yellow"),
    Light.RED: N_("red"),
}


@dataclass(frozen=True)
class PairMaps:
    """The two maps of a pair (energy per block, overlap above chance), with its name."""

    label: str
    light: Light
    shares: Heatmap | None
    overlap: Heatmap | None
    problem: str  # why there are no maps, or ""


@dataclass(frozen=True)
class CompatResult:
    report: CompatReport
    rows: tuple[BakeLoraRow, ...]  # the rows measured, as the form had them
    lines: tuple[str, ...]
    pairs: tuple[PairMaps, ...]
    worst: int  # the index of the worst pair (its map is shown first)


def light_text(light: Light) -> str:
    """The name of a light in the language of the window (in Italian it agrees with "luce",
    feminine, the word the sentences that hold it use)."""
    return t(_LIGHT_WORDS[light])


def _group(row: BakeLoraRow, number: int) -> LoraGroup:
    """The `--lora` group of a row, as the command line would have it (the form checked it)."""
    strength = parse_strength(row.strength, f"lora-{number - 1}-strength", number)
    weights = None if weights_is_default(row.weights) else row.weights.strip()
    source = parse_source_blocks(row.source_blocks, f"lora-{number - 1}-source-blocks", number)
    return LoraGroup(Path(os.path.abspath(row.path.strip())), strength, weights, source)


def _request(groups: tuple[LoraGroup, ...], base: str) -> CompatRequest:
    entries = tuple(read_entry(n, group) for n, group in enumerate(groups, start=1))
    first = prepare_merge(LoraMergeRequest(entries))  # headers only: this tells the generation
    weighted = tuple(
        weighted_entry(n, entry, group, first)
        for n, (entry, group) in enumerate(zip(entries, groups, strict=True), start=1)
    )
    path = Path(os.path.abspath(base.strip())) if base.strip() else None
    return CompatRequest(weighted, base_header(path))


def _pair_maps(pair: PairResult, blocks: int) -> PairMaps:
    label = t(
        "LoRA {a} + LoRA {b} ({name_a}, {name_b}): {light}",
        a=pair.a + 1,
        b=pair.b + 1,
        name_a=pair.name_a,
        name_b=pair.name_b,
        light=light_text(pair.light),
    )
    try:
        shares, overlap = heatmaps_from_pair(pair, blocks=blocks)
    except InvalidHeatmapData as problem:
        return PairMaps(label, pair.light, None, None, str(problem))
    return PairMaps(label, pair.light, shares, overlap, "")


def check_loras(
    rows: tuple[BakeLoraRow, ...],
    base: str,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> CompatResult:
    """Check the LoRAs of `rows` used together, with the base checkpoint `base` ("" for none)."""
    groups = tuple(_group(row, number) for number, row in enumerate(rows, start=1))
    report = check_compatibility(_request(groups, base), progress=progress, cancel=cancel)
    lines = compat_lines(report, groups=groups)
    pairs = tuple(_pair_maps(pair, report.target_blocks) for pair in report.pairs)
    return CompatResult(report, rows, tuple(lines), pairs, report.pairs.index(worst_pair(report)))


def merge_rows(result: CompatResult, suggestion: Suggestion) -> tuple[BakeLoraRow, ...] | None:
    """The rows for the Merge LoRA page with `suggestion` applied: the strength it gives, or the
    block weights; None for a suggestion with no value to use (trigger words, the conflict fix,
    a strength that no value fixes)."""
    rows = list(result.rows)
    if not 0 <= suggestion.lora < len(rows):
        return None
    row = rows[suggestion.lora]
    if suggestion.kind == "lower_strength" and suggestion.strength is not None:
        rows[suggestion.lora] = replace(row, strength=f"{suggestion.strength:g}")
    elif suggestion.kind == "limit_blocks" and suggestion.weights_text is not None:
        rows[suggestion.lora] = replace(row, weights=suggestion.weights_text)
    else:
        return None
    return tuple(rows)


def _absolute(row: BakeLoraRow) -> str | None:
    text = row.path.strip()
    return os.path.abspath(text) if text else None


def dropped_loras(
    current: tuple[BakeLoraRow, ...], sent: tuple[BakeLoraRow, ...]
) -> tuple[str, ...]:
    """The names of the files in `current` (the list of the Merge LoRA page) that are not among
    the rows `sent`: what the hand-over would take away. Empty rows are not counted."""
    kept = {_absolute(row) for row in sent}
    return tuple(
        Path(path).name
        for path in (_absolute(row) for row in current)
        if path is not None and path not in kept
    )


def save_json(result: CompatResult, dest: str) -> Path:
    """Write the whole report as JSON to a new file `dest`; refused when it exists."""
    path = check_json_destination(Path(os.path.abspath(dest.strip())))
    return write_json(compat_document(result.report), path)


def save_csv(result: CompatResult, dest: str) -> Path:
    """Write one row per pair and scope as CSV to a new file `dest`; refused when it exists."""
    path = check_csv_destination(Path(os.path.abspath(dest.strip())))
    return write_csv(COMPAT_COLUMNS, compat_rows(result.report), path)
