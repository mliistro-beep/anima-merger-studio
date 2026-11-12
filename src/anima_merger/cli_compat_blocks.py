"""The per-block maps of `compat`: one row per main block of a pair.

Columns: the share of the DiT energy of each LoRA in the block, the cosine with a signed bar
(`+` for the same direction, `-` for opposite ones; 20 characters are a cosine of 1), the overlap
above chance, the strength ratio and a light letter (G, Y or R: the worst of the three lights of
the block). A block where one of the LoRAs has a small share is not judged: its letter is `.` and
the row says `small share`.
"""

from anima_merger.cli_compat_table import number, pair_label, table
from anima_merger.cli_format import percent
from anima_merger.core.compat_types import (
    LIGHT_ORDER,
    BlockRow,
    CompatReport,
    Light,
    PairResult,
    worst_light,
)
from anima_merger.core.compat_verdict import (
    COSINE_RED_ABOVE,
    OVERLAP_RED_ABOVE,
    SIGNIFICANT_SHARE_OF_EVEN,
    STRENGTH_RED_ABOVE,
)

BAR_WIDTH = 20  # characters of a cosine of 1
_LETTERS = {Light.GREEN: "G", Light.YELLOW: "Y", Light.RED: "R"}
_NOT_JUDGED = "."
_NOT_MEASURED = "?"  # judged block with no measure to give a light
_HEADER = ("block", "share 1", "share 2", "cosine", "bar", "overlap", "strength", "light")


def bar_of(cosine: float | None) -> str:
    """The signed bar of a cosine: `+` or `-` repeated, `BAR_WIDTH` characters at most."""
    if cosine is None:
        return ""
    length = min(round(abs(cosine) * BAR_WIDTH), BAR_WIDTH)
    return ("+" if cosine > 0 else "-") * length


def severity(pair: PairResult) -> float:
    """How far the whole-model measures of a pair are from their red limits: the largest of
    |cosine| / red limit, overlap above chance / red limit and strength ratio / red limit (a
    measure that is not defined counts as 0)."""
    total = pair.total
    return max(
        abs(total.cosine or 0.0) / COSINE_RED_ABOVE,
        (total.overlap_adjusted or 0.0) / OVERLAP_RED_ABOVE,
        (total.strength_ratio or 0.0) / STRENGTH_RED_ABOVE,
    )


def worst_pair(report: CompatReport) -> PairResult:
    """The pair with the worst light; of equal lights, the one with the largest `severity`."""
    return max(report.pairs, key=lambda pair: (LIGHT_ORDER[pair.light], severity(pair)))


def _letter(row: BlockRow) -> str:
    lights = [
        light
        for light in (row.cosine_light, row.overlap_light, row.strength_light)
        if light is not None
    ]
    if not row.significant:
        return _NOT_JUDGED
    return _LETTERS[worst_light(lights)] if lights else _NOT_MEASURED


def _note(row: BlockRow) -> str:
    if not row.significant:
        return "  small share"
    return "  not measured" if _letter(row) == _NOT_MEASURED else ""


def _row(row: BlockRow) -> tuple[str, ...]:
    m = row.measures
    return (
        str(row.block),
        percent(row.share_a),
        percent(row.share_b),
        number(m.cosine, "+.3f"),
        bar_of(m.cosine).ljust(BAR_WIDTH),
        number(m.overlap_adjusted, ".2f"),
        number(m.strength_ratio, ".2f"),
        _letter(row) + _note(row),
    )


def _map(pair: PairResult, title: str, blocks: int) -> list[str]:
    header = (*_HEADER[:1], f"share {pair.a + 1}", f"share {pair.b + 1}", *_HEADER[3:])
    small = percent(SIGNIFICANT_SHARE_OF_EVEN / blocks)
    return [
        title,
        *table([header, *(_row(row) for row in pair.blocks)]),
        "  light: G green, Y yellow, R red (the worst of cosine, overlap above chance and "
        "strength in the block). A block where a LoRA has a small share (under "
        f"{small} of its energy) is not judged: its letter is '.'; '?' means the block is judged "
        "but no measure was possible. Bar: + same direction, - opposite, 20 characters are a "
        "cosine of 1",
    ]


def block_map_lines(report: CompatReport, *, all_pairs: bool) -> list[str]:
    """The map of the worst pair, or of every pair with `all_pairs`."""
    shown = list(report.pairs) if all_pairs else [worst_pair(report)]
    lines: list[str] = []
    for pair in shown:
        if len(report.pairs) == 1 or all_pairs:
            title = f"Blocks of pair {pair_label(pair)}:"
        else:
            title = f"Blocks of the worst pair ({pair_label(pair)}):"
        lines += ([""] if lines else []) + _map(pair, title, report.target_blocks)
    return lines
