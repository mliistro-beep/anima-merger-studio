"""The CSV table of `compat`: one row per pair and scope.

Every row names the pair (`a`, `b`, their 1-based positions `a_index`, `b_index` and strengths)
and ends with the light of the pair (`pair_light`). Scopes: `total` (the whole transformer),
`block` (one row per main block), `component`, `prompt` (the modules that read the prompt,
cross_attn k and v) and `text_encoder` (only when both LoRAs have such modules). The lights come
from the report and are filled for `total` and `block` rows only; a block that is not significant
has `significant` false and no lights. Numbers have 6 significant digits and an empty cell when
they are not known; the names of the LoRAs are text cells made safe against spreadsheet formulas.
"""

from dataclasses import dataclass

from anima_merger.cli_op_format import csv_number
from anima_merger.core.compat_types import (
    BlockRow,
    CompatReport,
    Light,
    PairMeasures,
    PairResult,
)
from anima_merger.core.escape import csv_text_cell

COMPAT_COLUMNS: tuple[str, ...] = (
    "a",
    "b",
    "a_index",
    "b_index",
    "strength_a",
    "strength_b",
    "scope",
    "block",
    "component",
    "share_a",
    "share_b",
    "significant",
    "cosine",
    "overlap",
    "chance",
    "overlap_adjusted",
    "strength_ratio",
    "cosine_light",
    "overlap_light",
    "strength_light",
    "pair_light",
)
NO_LIGHTS: tuple[Light | None, Light | None, Light | None] = (None, None, None)


@dataclass(frozen=True)
class _Who:
    """A pair with the strengths of its two LoRAs, for the columns next to the names."""

    pair: PairResult
    strength_a: float
    strength_b: float


def _light(light: Light | None) -> str:
    return "" if light is None else light.value


def _row(
    who: _Who,
    scope: str,
    measures: PairMeasures,
    *,
    block: int | None = None,
    component: str = "",
    shares: tuple[float, float] | None = None,
    significant: bool | None = None,
    lights: tuple[Light | None, Light | None, Light | None] = NO_LIGHTS,
) -> list[str]:
    share_a, share_b = (
        ("", "") if shares is None else (csv_number(shares[0]), csv_number(shares[1]))
    )
    pair = who.pair
    return [
        csv_text_cell(pair.name_a),
        csv_text_cell(pair.name_b),
        str(pair.a + 1),
        str(pair.b + 1),
        csv_number(who.strength_a),
        csv_number(who.strength_b),
        scope,
        "" if block is None else str(block),
        csv_text_cell(component),
        share_a,
        share_b,
        "" if significant is None else str(significant).lower(),
        csv_number(measures.cosine),
        csv_number(measures.overlap),
        csv_number(measures.chance),
        csv_number(measures.overlap_adjusted),
        csv_number(measures.strength_ratio),
        *(_light(light) for light in lights),
        pair.light.value,
    ]


def _block_row(pair: _Who, row: BlockRow) -> list[str]:
    return _row(
        pair,
        "block",
        row.measures,
        block=row.block,
        shares=(row.share_a, row.share_b),
        significant=row.significant,
        lights=(row.cosine_light, row.overlap_light, row.strength_light),
    )


def _pair_rows(who: _Who) -> list[list[str]]:
    pair = who.pair
    whole = (pair.total_cosine_light, pair.total_overlap_light, pair.total_strength_light)
    rows = [_row(who, "total", pair.total, lights=whole)]
    rows += [_block_row(who, row) for row in pair.blocks]
    rows += [_row(who, "component", c.measures, component=c.component) for c in pair.components]
    prompt = pair.prompt
    rows.append(_row(who, "prompt", prompt.measures, shares=(prompt.share_a, prompt.share_b)))
    if pair.text_encoder is not None:
        rows.append(_row(who, "text_encoder", pair.text_encoder))
    return rows


def compat_rows(report: CompatReport) -> list[list[str]]:
    """The rows of the CSV table, in the order of `COMPAT_COLUMNS`."""
    strengths = [item.strength for item in report.loras]
    return [
        row
        for pair in report.pairs
        for row in _pair_rows(_Who(pair, strengths[pair.a], strengths[pair.b]))
    ]
