"""The lines `blocks` prints before and after the lines of its grid, built as plain strings."""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_grid_plan import GridPlan
from anima_merger.preview.block_ranges import EXTRA_CELLS, runs_text, value_text
from anima_merger.preview.blocks_scores import OFF_MIN_MEAN_DIFF, CellScore, ranked
from anima_merger.preview.grid_sheet_job import BlocksSpec
from anima_merger.preview.run_process import ScoreLine

_PERCENT = 100
DIFFS_WRITTEN = (
    "Difference images written: {count} in {folder} (diff_NN.png, one for each cell but the "
    "reference: the grey is the difference from the reference times 4, black is no difference)"
)
RANKING_TITLE = (
    "Groups of blocks by the share of the effect of the LoRA that each makes (probabile: the "
    "difference of the cell from the reference over the difference of the LoRA off from it)"
)
RANKING_HINT = (
    "Reading it: a high share means that scaling those blocks changes the image almost as much "
    "as removing the whole LoRA, so the LoRA does much of its work there; a low share means "
    "those blocks add little for this prompt and seed. The shares need not add up to 100%, as "
    "blocks work together, and a value other than 0 can go over 100%. It is one image for each "
    "group: try another --seed before you trust a small gap, and open the diff_NN.png images "
    "to see where the change is (probabile)"
)
NO_EFFECT = (
    "The LoRA off barely differs from the reference (a mean difference below {floor:g} of 255), "
    "so the LoRA changed almost nothing for this prompt and seed and there is no effect to share: "
    "the groups cannot be ranked. Try a higher --strength, another prompt or another --seed "
    "(probabile)"
)
NOT_SCORED = (
    "The scores of the cells were not reported, so there is no ranking here. The table of scores "
    "{table} has them"
)


def blocks_lines(plan: GridPlan, value: float) -> list[str]:
    """What is analysed: the LoRA, the blocks it has weights in and the value tried."""
    lora = plan.plan.loras[0]
    name = safe_text(lora.path.name)
    tried = len(plan.cells) - EXTRA_CELLS
    scaled = value_text(value)
    lines = [
        f"Blocks analysis of LoRA 1 ({name}) at strength {lora.strength:g}: "
        f"{tried} {'cell' if tried == 1 else 'cells'} with the blocks scaled to {scaled}, "
        "the reference (the LoRA on every block) and the LoRA off"
    ]
    if lora.problem is None:
        lines.append(f"The LoRA has weights in {len(lora.blocks)} blocks: {runs_text(lora.blocks)}")
    return lines


def _scores(spec: BlocksSpec, lines: Sequence[ScoreLine]) -> tuple[CellScore, ...] | None:
    """The score of every cell of `spec`, or None when the script did not report one of them."""
    reported = {line.file: line for line in lines}
    if any(cell.file not in reported for cell in spec.cells):
        return None
    return tuple(
        CellScore(
            cell.file,
            cell.label,
            cell.blocks,
            cell.value,
            reported[cell.file].mean_diff,
            reported[cell.file].changed_pct,
            reported[cell.file].share,
        )
        for cell in spec.cells
    )


def _ranking_line(place: int, score: CellScore, width: int) -> str:
    share = "share n/a" if score.share is None else f"share {score.share * _PERCENT:3.0f}%"
    return (
        f"  {place}. {safe_text(score.label):<{width}}  {share}  mean diff {score.mean_diff:.1f}  "
        f"changed {score.changed_pct:.1f}%"
    )


def _ranking_lines(scores: Sequence[CellScore]) -> list[str]:
    groups = ranked(scores)
    if all(score.share is None for score in groups):
        return [NO_EFFECT.format(floor=OFF_MIN_MEAN_DIFF)]
    width = max(len(safe_text(score.label)) for score in groups)
    return [
        RANKING_TITLE,
        *(_ranking_line(place, score, width) for place, score in enumerate(groups, 1)),
        RANKING_HINT,
    ]


def blocks_result_lines(
    spec: BlocksSpec,
    diffs: Sequence[str],
    tables: Sequence[str],
    scores: Sequence[ScoreLine],
) -> list[str]:
    """What `blocks` shows after the sheets: the difference images, the table of scores and the
    ranking of the groups of blocks."""
    lines = []
    if diffs:
        lines.append(
            DIFFS_WRITTEN.format(count=len(diffs), folder=safe_text(str(Path(diffs[0]).parent)))
        )
    lines += [f"Scores written: {safe_text(path)}" for path in tables]
    found = _scores(spec, scores)
    if found is None:
        table = safe_text(tables[0]) if tables else "blocks.csv"
        return [*lines, NOT_SCORED.format(table=table)]
    return [*lines, *_ranking_lines(found)]
