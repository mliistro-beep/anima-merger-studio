"""The scores of the cells of `blocks`, and the texts made from them (no Pillow, no files).

Each cell is compared with the reference (the LoRA as it is, on every block), pixel by pixel on
the three channels, 0 to 255:

- `mean_diff`: the mean absolute difference of all the channel values;
- `changed_pct`: the percentage of the pixels where some channel differs by more than
  `CHANGED_THRESHOLD`;
- `share`: `mean_diff` of the cell over `mean_diff` of the cell with the LoRA off, that is the
  part of the whole effect of the LoRA that the change of those blocks reproduces (1 is all of
  it; above 1 the value made more than the LoRA does). It is unknown when the LoRA off barely
  differs from the reference (`OFF_MIN_MEAN_DIFF`): there is no effect to share, and a division
  by a number that small would only magnify noise.

The difference image of a cell is grey: the largest channel difference of each pixel times
`DIFF_GAIN`, up to 255 (black is no difference). The runtime reads and writes the PNG files
(`runtime_scripts/blocks_draw.py`); this module only works on bytes.
"""

import csv
import io
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from operator import sub

from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.grid_sheet_job import BlocksSpec
from anima_merger.preview.grid_sheet_layout import DiffCell

CHANGED_THRESHOLD = 8  # of 255: a smaller difference is noise of the sampling, not a change
DIFF_GAIN = 4  # the difference image shows a difference of 64 or more at full white
CHANNELS = 3
OFF_MIN_MEAN_DIFF = 0.05  # of 255: below it the LoRA off is, for the eye, the reference
CSV_COLUMNS = ("cell", "label", "blocks", "value", "mean_diff", "changed_pct", "share_of_effect")
CSV_HEADER = ",".join(CSV_COLUMNS)
DIFF_PREFIX = "diff_"
_CELL_PREFIX = "cell_"
_PERCENT = 100
_UNKNOWN_SHARE = "share not known"
_BYTE_VALUES = range(256)
_AMPLIFY = bytes(min(255, value * DIFF_GAIN) for value in _BYTE_VALUES)
_IS_CHANGED = bytes(int(value > CHANGED_THRESHOLD) for value in _BYTE_VALUES)


class ScoreError(AnimaMergerError):
    """The cells cannot be compared; the message says what to do."""


@dataclass(frozen=True)
class RgbImage:
    """An image as the scores read it: its size and `width * height * 3` bytes, R, G, B."""

    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        if (
            self.width < 1
            or self.height < 1
            or len(self.pixels) != (self.width * self.height * CHANNELS)
        ):
            raise ScoreError(
                "An image of the cells has pixels that do not fill its size, so it cannot be "
                "compared. Run the command again to make the cell once more"
            )


@dataclass(frozen=True)
class Comparison:
    mean_diff: float
    changed_pct: float
    difference: bytes  # one byte for each pixel


@dataclass(frozen=True)
class CellScore:
    """The scores of one cell, with the texts of its row (`blocks` and `value` are empty for the
    reference and the LoRA off); `share` is None when it is not known."""

    file: str
    label: str
    blocks: str
    value: str
    mean_diff: float
    changed_pct: float
    share: float | None


def compare(reference: RgbImage, other: RgbImage) -> Comparison:
    """The scores of `other` against `reference`; ScoreError when they differ in size."""
    if (reference.width, reference.height) != (other.width, other.height):
        raise ScoreError(
            "The images of the cells are not all the same size, so they cannot be compared. "
            "Use the same width and height for the whole run"
        )
    steps = bytes(map(abs, map(sub, reference.pixels, other.pixels)))
    largest = bytes(map(max, steps[0::3], steps[1::3], steps[2::3]))
    pixels = len(largest)
    return Comparison(
        mean_diff=sum(steps) / len(steps),
        changed_pct=sum(largest.translate(_IS_CHANGED)) * _PERCENT / pixels,
        difference=largest.translate(_AMPLIFY),
    )


def share_of_effect(mean_diff: float, off_mean_diff: float) -> float | None:
    """The part of the effect of the LoRA that a cell makes, or None when the LoRA off barely
    differs from the reference (less than `OFF_MIN_MEAN_DIFF`: nothing worth dividing by)."""
    if off_mean_diff < OFF_MIN_MEAN_DIFF:
        return None
    return mean_diff / off_mean_diff


def diff_file_name(cell_file: str) -> str:
    """`diff_NN.png` for `cell_NN.png`."""
    return DIFF_PREFIX + cell_file.removeprefix(_CELL_PREFIX)


def cell_number(cell_file: str) -> int:
    return int(cell_file.removeprefix(_CELL_PREFIX).removesuffix(".png"))


SaveDiff = Callable[[str, tuple[int, int], bytes], None]  # (file name, (width, height), grey)


def analyse_cells(
    spec: BlocksSpec, read: Callable[[str], RgbImage], save_diff: SaveDiff
) -> tuple[CellScore, ...]:
    """The scores of every cell of `spec`, in its order. `read` gives the image of a cell file;
    `save_diff` is given each difference image (every cell but the reference) as it is made, so
    only one is held at a time."""
    reference = read(spec.cells[0].file)
    made: list[tuple[Comparison | None, str, str, str, str]] = [
        (None, spec.cells[0].file, spec.cells[0].label, "", "")
    ]
    for cell in spec.cells[1:]:
        image = read(cell.file)
        result = compare(reference, image)
        save_diff(diff_file_name(cell.file), (image.width, image.height), result.difference)
        made.append((result, cell.file, cell.label, cell.blocks, cell.value))
    off = made[-1][0]
    off_mean = 0.0 if off is None else off.mean_diff
    return tuple(
        CellScore(
            file,
            label,
            blocks,
            value,
            0.0 if result is None else result.mean_diff,
            0.0 if result is None else result.changed_pct,
            share_of_effect(0.0 if result is None else result.mean_diff, off_mean),
        )
        for result, file, label, blocks, value in made
    )


def ranked(scores: Sequence[CellScore]) -> list[CellScore]:
    """The groups of blocks (not the reference nor the LoRA off: the first and the last cell),
    the largest share first; a group whose share is not known goes last."""
    groups = scores[1:-1]
    return sorted(groups, key=lambda s: (s.share is None, -(s.share or 0.0)))


def _share_text(share: float | None) -> str:
    return "" if share is None else f"{share:.4f}"


def csv_text(scores: Iterable[CellScore]) -> str:
    """`blocks.csv`: a row for each cell. The share is a fraction (1 is the whole effect of the
    LoRA), `changed_pct` a percentage, and an unknown share is left empty."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for s in scores:
        writer.writerow(
            (
                cell_number(s.file),
                s.label,
                s.blocks,
                s.value,
                f"{s.mean_diff:.3f}",
                f"{s.changed_pct:.2f}",
                _share_text(s.share),
            )
        )
    return buffer.getvalue()


def captions(score: CellScore, *, is_reference: bool = False) -> tuple[str, ...]:
    """The lines under the difference image of a cell on the sheet."""
    if is_reference:
        return ("reference",)
    share = _UNKNOWN_SHARE if score.share is None else f"share {score.share * _PERCENT:.0f}%"
    return (f"diff {score.mean_diff:.1f}, {score.changed_pct:.1f}% changed", share)


def diff_cells(scores: Sequence[CellScore]) -> tuple[DiffCell, ...]:
    """What goes under each cell of the sheet: the difference image (none for the reference, the
    first cell) and the captions."""
    return tuple(
        DiffCell(
            cell=score.file,
            file=None if n == 0 else diff_file_name(score.file),
            captions=captions(score, is_reference=n == 0),
        )
        for n, score in enumerate(scores)
    )


def score_line(score: CellScore) -> str:
    """The text of the `SCORE` line of the protocol for a cell (`share` is `-` when unknown)."""
    share = "-" if score.share is None else f"{score.share:.6f}"
    return f"{score.file} {score.mean_diff:.6f} {score.changed_pct:.6f} {share}"
