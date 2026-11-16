"""Helpers of the heat map tests: small hand-made maps."""

from anima_merger.heatmap import Heatmap, HeatRow, Mode, Reading


def single(
    *rows: tuple[str | None, tuple[float | None, ...]],
    reading: Reading | None = None,
    notes: tuple[str, ...] = (),
    title: str = "Energy per block",
    unit: str = "% of the energy",
    fixed_maximum: float | None = None,
) -> Heatmap:
    """A single-mode map with these (part, values) rows; the blocks are the length of a row."""
    return Heatmap(
        title=title,
        unit=unit,
        mode=Mode.SINGLE,
        blocks=len(rows[0][1]),
        rows=tuple(HeatRow(part, values) for part, values in rows),
        reliability="certo",
        reading=reading,
        notes=notes,
        fixed_maximum=fixed_maximum,
    )


def comparison(values: tuple[float | None, ...], *, notes: tuple[str, ...] = ()) -> Heatmap:
    """A comparison-mode map with one row."""
    return Heatmap(
        title="A against B",
        unit="points of share",
        mode=Mode.COMPARISON,
        blocks=len(values),
        rows=(HeatRow(None, values),),
        reliability="certo",
        label_a="LoRA 1",
        label_b="LoRA 2",
        notes=notes,
    )
