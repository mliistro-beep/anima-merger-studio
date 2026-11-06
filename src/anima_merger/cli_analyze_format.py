"""The text of the `analyze` command, as plain strings (no printing, no I/O, no torch).

Everything that comes from a file goes through `safe_text`. The numbers are certain for the
file; what they say about images is not claimed.
"""

from anima_merger.cli_format import describe, format_size, safe_text
from anima_merger.core.analyze_types import CheckpointAnalysis, MetadataSplit, NameList, WeightScan
from anima_merger.core.arch import GENERATIONS
from anima_merger.core.inspect import FileKind, FileReport

_MAX_SHOWN_ITEMS = 3


def plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _parameters(count: int) -> str:
    return f"{count:,} parameter" + ("" if count == 1 else "s")


def _names(items: NameList) -> str:
    shown = ", ".join(safe_text(name) for name in items.shown[:_MAX_SHOWN_ITEMS])
    more = items.total - min(len(items.shown), _MAX_SHOWN_ITEMS)
    return f"{shown} and {more} more" if more else shown


def _generation_text(analysis: CheckpointAnalysis) -> str:
    spec = GENERATIONS.get(analysis.block_count or 0)
    label = "unknown generation" if spec is None else spec.label
    blocks = (
        "unknown number of blocks"
        if analysis.block_count is None
        else f"{analysis.block_count} blocks"
    )
    variant = "none" if analysis.variant is None else analysis.variant
    prefix = "none found" if analysis.prefix is None else analysis.prefix
    return f"{label}, {blocks}; variant: {variant}; key prefix: {safe_text(prefix)}"


def _identity_lines(analysis: CheckpointAnalysis) -> list[str]:
    lines = [
        f"File: {safe_text(analysis.file_name)} ({format_size(analysis.size_bytes)}, "
        f"{plural(analysis.tensor_count, 'tensor', 'tensors')}, "
        f"{_parameters(analysis.parameter_count)})",
        ("Looks like: " if analysis.rejection else "Generation: ") + _generation_text(analysis),
        "Storage types:",
        *(
            f"  {d.dtype}: {plural(d.tensors, 'tensor', 'tensors')}, {_parameters(d.parameters)}"
            for d in analysis.dtypes
        ),
    ]
    if analysis.mixed_float_dtypes:
        lines.append(
            "Mixed float types: more than one float type is stored in this file (information, "
            "not an error: real files may keep some tensors in another precision)"
        )
    if analysis.groups:
        lines.append("Tensors by group:")
        lines += [
            f"  {g.group:<14} {plural(g.tensors, 'tensor', 'tensors'):>11}  "
            f"{_parameters(g.parameters):>18}"
            for g in analysis.groups
        ]
    return lines


def _key_lines(analysis: CheckpointAnalysis) -> list[str]:
    if analysis.rejection is None:
        return [
            "Keys: all the keys of the layout of this generation are present and there are no "
            "others (certo, from the header)"
        ]
    lines = ["Not analysed: the structure check rejected this file (the error is printed below)."]
    missing, extra = analysis.missing_keys, analysis.extra_keys
    if missing.total:
        lines.append(
            f"  {plural(missing.total, 'key', 'keys')} missing from the layout (for example "
            f"{_names(missing)})"
        )
    if extra.total:
        lines.append(
            f"  {plural(extra.total, 'key', 'keys')} that the layout does not have (for example "
            f"{_names(extra)})"
        )
    return lines


def _metadata_lines(metadata: MetadataSplit) -> list[str]:
    lines = ["Metadata (stated by the file, not verified by this app):"]
    if metadata.recipe is not None:
        recipe = metadata.recipe
        sources = ", ".join(f"{label}: {safe_text(name)}" for label, name in recipe.source_labels())
        lines.append(
            f"  Recipe of this app: method {recipe.method}; {sources} "
            "(see it all with 'anima-merger recipe FILE')"
        )
    if metadata.recipe_problem is not None:
        lines.append(
            f"  Recipe of this app that could not be read: {safe_text(metadata.recipe_problem)}"
        )
    for title, total, items in (
        ("Training keys (ss_*)", metadata.training_total, metadata.training),
        ("Other keys", metadata.others_total, metadata.others),
    ):
        lines.append(f"  {title}: {total}")
        lines += [f"    {safe_text(i.key)}: {safe_text(i.value)}" for i in items]
        if total > len(items):
            lines.append(f"    ... and {total - len(items)} more (the JSON has the same cut)")
    return lines


def _integrity_lines(scan: WeightScan) -> list[str]:
    bad = scan.non_finite.total
    if bad:
        head = (
            "Integrity: PROBLEMS FOUND (the exit code is still 0: problems found in a file are "
            "results, not errors)"
        )
    elif scan.too_large.total:
        head = "Integrity: no NaN or infinite values; one thing to know, below"
    else:
        head = "Integrity: no problem found"
    lines = [
        head,
        f"  Tensors read: {scan.tensors_read}; skipped (not stored as numbers): "
        f"{scan.tensors_skipped}",
    ]
    if bad:
        lines.append(
            f"  {plural(bad, 'tensor', 'tensors')} with NaN or infinite values "
            f"(NaN values: {scan.nan_values}, infinite values: {scan.inf_values}): "
            f"{_names(scan.non_finite)}. The file is damaged or the process that made it failed"
        )
    if scan.too_large.total:
        lines.append(
            f"  {plural(scan.too_large.total, 'tensor', 'tensors')} with values too large for this "
            f"app's float32 math ({scan.too_large_values} values, above about 3.4e38): "
            f"{_names(scan.too_large)}. The file is not necessarily damaged, but this app cannot "
            "use these values as they are; they are left out of the norms"
        )
    if scan.zero.total:
        lines.append(
            f"  {plural(scan.zero.total, 'tensor', 'tensors')} with all values zero: "
            f"{_names(scan.zero)}. This can be normal (probable): the blocks added when Anima "
            "grew to 40 and 52 blocks were made with some projections set to zero"
        )
    return lines


def _norm_lines(scan: WeightScan) -> list[str]:
    lines = [
        "Norm of the weights per block and group (L2, certo as a number; it says how big the "
        "weights are, not what they do):"
    ]
    lines += [
        f"  {safe_text(row.label):<14} {plural(row.tensors, 'tensor', 'tensors'):>10}  "
        f"{row.l2_norm:.6g}"
        for row in scan.norms
    ]
    return lines


def analysis_lines(analysis: CheckpointAnalysis, *, weights_read: bool) -> list[str]:
    """The whole report of `analyze`."""
    lines = [*_identity_lines(analysis), *_key_lines(analysis), *_metadata_lines(analysis.metadata)]
    if analysis.scan is not None:
        return [*lines, *_integrity_lines(analysis.scan), *_norm_lines(analysis.scan)]
    if not weights_read:
        lines.append(
            "Weights: not read (--header-only): no integrity check and no norms. Run without "
            "--header-only to read them"
        )
    return lines


_LORA_KINDS = (FileKind.LORA, FileKind.LORA_REJECTED)
_NEXT = "Use 'anima-merger inspect FILE' to see what the file is"


def not_checkpoint_text(path: str, report: FileReport, *, is_lora: bool) -> str:
    """What to say when the file is not a checkpoint: what it is, and where to look instead."""
    name = safe_text(path)
    if is_lora or report.kind in _LORA_KINDS:
        return (
            f"{name}: this file is a LoRA, and analysing a LoRA is not available yet in this "
            "command (it comes later). Use 'anima-merger inspect FILE' to see its format, rank "
            "and modules, and 'anima-merger blockmap FILE' to see where it changes the model"
        )
    what = safe_text(describe(report) or report.group)
    return (
        f"{name}: this is not an Anima checkpoint ({safe_text(report.group)}"
        f"{': ' + what if what else ''}), and 'analyze' only reads checkpoints. {_NEXT}"
    )
