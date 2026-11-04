"""Checks between the checkpoints of an operation: shapes, generations, the same file, variants.

All of it is read from headers already read: no tensor data is needed. Every function returns
findings and never raises for an expected combination.
"""

import os
from collections.abc import Sequence
from pathlib import Path

from anima_merger.core.arch.layout import SIZE_NAMES
from anima_merger.core.messages import count_phrase, message
from anima_merger.core.safety_turbo import turbo_findings
from anima_merger.core.safety_types import (
    Code,
    Finding,
    LoadedCheckpoint,
    Reliability,
    SafetyReport,
    error,
    warning,
)

_COPIED_KINDS = ("buffer", "opaque")
_SHOWN_SIZES = 4


def check_checkpoints(models: Sequence[LoadedCheckpoint]) -> SafetyReport:
    """What is wrong or worth telling when these checkpoints are combined (first one is A)."""
    findings: list[Finding] = []
    findings += check_distinct_files([m.header.path for m in models]).findings
    findings += _shape_findings(models)
    findings += _generation_findings(models)
    findings += _connector_findings(models)
    findings += turbo_findings(models)
    return SafetyReport(tuple(findings))


def _same_file(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except (OSError, ValueError):  # a file that is missing or unreadable: compare the paths
        return Path(first).absolute() == Path(second).absolute()


def check_distinct_files(paths: Sequence[Path]) -> SafetyReport:
    """A warning for each file chosen more than once (links and the same path included)."""
    findings: list[Finding] = []
    covered: set[int] = set()
    for index, path in enumerate(paths):
        if index in covered:
            continue
        repeats = [j for j in range(index + 1, len(paths)) if _same_file(path, paths[j])]
        covered.update(repeats)
        if repeats:
            findings.append(
                warning(
                    Code.SAME_FILE_TWICE,
                    message(
                        path,
                        f"this file was chosen {len(repeats) + 1} times, so combining it with "
                        "itself changes nothing",
                        "Choose a different file for each input, or remove the repeated one",
                    ),
                )
            )
    return SafetyReport(tuple(findings))


def _blended_shapes(model: LoadedCheckpoint) -> dict[str, tuple[int, ...]]:
    """Canonical key -> shape of the tensors that are blended (not copied buffers or opaque)."""
    return {
        info.canonical: model.header.tensors[key].shape
        for key, info in model.model.keys.items()
        if info.kind not in _COPIED_KINDS
    }


def all_shapes(model: LoadedCheckpoint) -> dict[str, tuple[int, ...]]:
    return {
        info.canonical: model.header.tensors[key].shape
        for key, info in model.model.keys.items()
        if info.kind != "opaque"
    }


def _size_differences(
    first: LoadedCheckpoint, other: LoadedCheckpoint, keys: Sequence[str]
) -> list[str]:
    """Plain words for the named sizes that differ, among those the differing tensors use."""
    sizes_a = first.model.profile.derive_sizes(all_shapes(first))
    sizes_b = other.model.profile.derive_sizes(all_shapes(other))
    used = {
        symbol
        for key in keys
        for _, symbol in first.model.profile.tensors[key].shape
        if sizes_a.get(symbol) != sizes_b.get(symbol)
    }
    return [f"{SIZE_NAMES[s]} {sizes_a[s]} against {sizes_b[s]}" for s in sorted(used)]


def _shape_findings(models: Sequence[LoadedCheckpoint]) -> list[Finding]:
    findings: list[Finding] = []
    if not models:
        return findings
    first, rest = models[0], models[1:]
    shapes_a = _blended_shapes(first)
    for other in rest:
        shapes_b = _blended_shapes(other)
        differing = [k for k, shape in shapes_a.items() if k in shapes_b and shapes_b[k] != shape]
        if not differing:
            continue
        examples = [f"{k}: {shapes_a[k]} against {shapes_b[k]}" for k in differing]
        sizes = _size_differences(first, other, differing)
        why = f"; they differ in {', '.join(sizes[:_SHOWN_SIZES])}" if sizes else ""
        findings.append(
            error(
                Code.SHAPES_DIFFER,
                message(
                    other.header.path,
                    f"its tensors do not have the shapes of {first.header.path.name!r}: "
                    + count_phrase("tensor differs", "tensors differ", examples)
                    + why,
                    "Use checkpoints of the same model size: shapes that differ cannot be blended",
                ),
            )
        )
    return findings


def _generation_findings(models: Sequence[LoadedCheckpoint]) -> list[Finding]:
    if len({m.model.block_count for m in models}) < 2:
        return []
    first = models[0]
    largest = max(models, key=lambda m: m.model.block_count)
    listing = ", ".join(
        f"{m.header.path.name!r} has {m.model.block_count} blocks "
        f"({m.model.profile.generation.label})"
        for m in models
    )
    a_name = first.header.path.name
    if first.model.block_count < largest.model.block_count:
        return [
            error(
                Code.LARGER_MODEL_NOT_A,
                message(
                    first.header.path,
                    f"model A is {a_name!r} with {first.model.block_count} blocks, but "
                    f"{largest.header.path.name!r} has {largest.model.block_count} blocks "
                    f"({listing}): the larger model must be A, because a file is never mapped "
                    "down to fewer blocks",
                    "Put the larger checkpoint first, as model A",
                ),
            )
        ]
    return [
        warning(
            Code.GENERATIONS_DIFFER,
            message(
                first.header.path,
                f"the checkpoints are of different generations ({listing}). Here model A is "
                f"{a_name!r}, the largest: the blocks of the smaller ones are mapped onto it. "
                "The mapping between these generations is known data (certain), but its effect "
                "on the merged model is not verified on Anima",
                "Check a test image of the result against the originals before trusting it",
            ),
            Reliability.TO_VERIFY,
        )
    ]


def _connector_findings(models: Sequence[LoadedCheckpoint]) -> list[Finding]:
    holders = [(m, v) for m in models if (v := m.model.variant) is not None]
    if not holders or len(holders) == len(models):
        return []
    first = models[0]
    variant = holders[0][1]
    names = ", ".join(repr(m.header.path.name) for m, _ in holders)
    if first.model.variant is not None:
        effect = (
            f"{names} has the {variant.label} and the others do not: the one of model A is kept "
            "as it is in the output"
        )
    else:
        effect = (
            f"{names} has the {variant.label}, but model A does not: it is dropped and the "
            "output has no connector"
        )
    return [
        warning(
            Code.CONNECTOR_MISMATCH,
            message(
                first.header.path,
                effect,
                f"Mix only models of the same kind if you can; note that {variant.requirements}",
            ),
        )
    ]
