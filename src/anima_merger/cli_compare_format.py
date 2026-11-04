"""The text of the `compare` command, as plain strings (no printing, no I/O, no torch)."""

from anima_merger.cli_analyze_format import plural
from anima_merger.cli_format import safe_text
from anima_merger.core.analyze_compare_types import Comparison, DistanceStats, UnmatchedGroup
from anima_merger.core.arch import GENERATIONS

_REASONS = {
    "inserted_block": "only A has (a block added when Anima grew)",
    "copied_not_compared": (
        "of A that a merge copies from A as they are, not blended, so they are not compared "
        "(buffers and the Semantic Connector)"
    ),
    "not_used": "of B that a merge does not use (not compared)",
    "shape_differs": "of A that have another shape in B (not compared)",
    "dtype_not_read": "of A that are not stored as numbers in A or B (not compared)",
}


def _stats_text(stats: DistanceStats | None) -> str:
    if stats is None:
        return "nothing to compare"
    relative = (
        "n/a (the norm of A is 0)" if stats.relative is None else f"{stats.relative * 100:.4g}%"
    )
    cosine = "n/a (a norm is 0)" if stats.cosine is None else f"{stats.cosine:.6f}"
    return (
        f"{plural(stats.tensors, 'tensor', 'tensors')}, {stats.identical} identical, delta norm "
        f"{stats.delta_norm:.6g}, relative {relative}, cosine {cosine}"
    )


def _model_line(role: str, name: str, generation: str, blocks: int) -> str:
    spec = next((g for g in GENERATIONS.values() if g.name == generation), None)
    label = generation if spec is None else spec.label
    return f"  {role}: {safe_text(name)} ({label}, {blocks} blocks)"


def _unmatched_line(item: UnmatchedGroup) -> str:
    what = plural(item.tensors, "tensor", "tensors")
    return f"  {safe_text(item.group)}: {what} {_REASONS[item.reason]}"


def comparison_lines(comparison: Comparison) -> list[str]:
    """The whole report of `compare`."""
    lines = [
        "Compare:",
        _model_line("A", comparison.name_a, comparison.generation_a, comparison.blocks_a),
        _model_line("B", comparison.name_b, comparison.generation_b, comparison.blocks_b),
    ]
    if comparison.swapped:
        lines.append(
            "Note: the files were swapped so that the larger model is A (nothing is written, so "
            "the order only changes the model the relative distance is measured against)."
        )
    lines += [
        f"Main blocks (all together): {_stats_text(comparison.main_blocks)}",
        f"Outside the blocks (x_embedder, t_embedder, llm_adapter, final_layer): "
        f"{_stats_text(comparison.extras)}",
        "  The two totals are kept apart on purpose: one huge llm_adapter tensor would dominate "
        "a single total.",
        "Per block (A's numbering; B n is the block of B it was compared with):",
    ]
    for block in comparison.blocks:
        source = "only A" if block.source_block is None else f"B {block.source_block}"
        lines.append(f"  block {block.block:>2} ({source}): {_stats_text(block.stats)}")
    lines.append("Per component, all main blocks together:")
    lines += [f"  {c.component}: {_stats_text(c.stats)}" for c in comparison.components]
    lines.append("Per group outside the blocks:")
    lines += [f"  {g.group}: {_stats_text(g.stats)}" for g in comparison.groups]
    if comparison.unmatched:
        lines.append("Not compared (listed, never hidden):")
        lines += [_unmatched_line(item) for item in comparison.unmatched]
    lines.append(
        "How to read it: the numbers are certain for these two files. A block's distance says "
        "where the models differ, not what changes; a small distance does not prove that the "
        "images will look alike (to verify on Anima, with generated images)."
    )
    return lines
