"""The findings of `check_lora_extract`, from headers alone (no tensor data).

They are what the two checkpoints make worth telling: the same file given twice, tensors that
only one of them has (the Semantic Connector of Anima-3.8B v1.1, which a LoRA cannot hold), the
weights stored in several types, the destination and the names the recipe stores in another form.
"""

import os
from pathlib import Path

from anima_merger.core.lora_extract_plan import ExtractPlan, PreparedExtract
from anima_merger.core.merge_recipe import name_finding
from anima_merger.core.messages import count_phrase, message
from anima_merger.core.output_destination import destination_findings, leftover_findings
from anima_merger.core.safety_types import (
    Code,
    Finding,
    LoadedCheckpoint,
    SafetyReport,
    error,
    warning,
)


def extract_report(
    prepared: PreparedExtract, plan: ExtractPlan, dest: str | Path | None, *, destination: bool
) -> SafetyReport:
    """All the findings; the destination is checked here only for `check_lora_extract`, an
    extraction checks it itself when it is about to write."""
    paths = [prepared.base.header.path, prepared.tuned.header.path]
    return SafetyReport.combine(
        SafetyReport(_same_file_findings(paths)),
        SafetyReport(_unmatched_findings(prepared)),
        SafetyReport(_type_findings(prepared, plan)),
        SafetyReport(tuple(f for f in (name_finding(p) for p in dict.fromkeys(paths)) if f)),
        SafetyReport(destination_findings(paths, dest) if destination else ()),
        SafetyReport(leftover_findings(dest)),
    )


def _same_file_findings(paths: list[Path]) -> tuple[Finding, ...]:
    """An error when base and tuned are one file (a link to it included): nothing to extract."""
    try:
        same = os.path.samefile(paths[0], paths[1])
    except (OSError, ValueError):  # unreadable: compare the paths
        same = paths[0].absolute() == paths[1].absolute()
    if not same:
        return ()
    return (
        error(
            Code.EXTRACT_SAME_FILE,
            message(
                paths[1],
                "the base and the tuned checkpoint are the same file, so their difference is "
                "zero and there is nothing to extract",
                "Give the base model and the trained model: two different files",
            ),
        ),
    )


def _canonical(model: LoadedCheckpoint) -> set[str]:
    return {info.canonical for info in model.model.keys.values()}


def _unmatched_findings(prepared: PreparedExtract) -> tuple[Finding, ...]:
    base, tuned = prepared.base, prepared.tuned
    keys_a, keys_b = _canonical(base), _canonical(tuned)
    only = sorted(keys_a ^ keys_b)
    if not only:
        return ()
    holder = base if keys_a - keys_b else tuned
    variant = holder.model.variant
    what = f"the {variant.label}" if variant is not None else "tensors the other does not have"
    return (
        warning(
            Code.EXTRACT_UNMATCHED_TENSORS,
            message(
                holder.header.path,
                count_phrase("tensor exists", "tensors exist", only)
                + f" in only one of the two checkpoints: this one has {what}",
                "Nothing is wrong. A LoRA cannot hold them, so they are not extracted: the LoRA "
                "covers the weights both checkpoints have",
            ),
        ),
    )


def _type_findings(prepared: PreparedExtract, plan: ExtractPlan) -> tuple[Finding, ...]:
    if len(plan.stored_types) < 2:
        return ()
    return (
        warning(
            Code.EXTRACT_MIXED_TYPES,
            message(
                prepared.tuned.header.path,
                f"its weights are stored in several types ({', '.join(plan.stored_types)}); the "
                f"LoRA is written in {plan.precision.value}, the widest of them",
                "Choose an output precision (fp32, bf16 or fp16) if you want another type",
            ),
        ),
    )
