"""The findings of `check_bake`, from headers and parsed LoRAs alone (no tensor data).

They join the checks of a LoRA on a checkpoint (`check_lora_on_checkpoint`: generation too large,
sizes, adaLN factor without adaLN modules, text encoder part left out, alpha in the metadata,
Turbo), what is specific to a bake (the remap in memory, modules not verified on Anima, the same
LoRA more than once, the generation notes of the file) and the names the recipe stores in
another form. A Turbo checkpoint is reported once, not once per LoRA.
"""

import os
from pathlib import Path

from anima_merger.core.lora_apply_plan import BakePlan
from anima_merger.core.lora_apply_prepare import Prepared, PreparedLora
from anima_merger.core.merge_recipe import name_finding
from anima_merger.core.messages import message
from anima_merger.core.safety import SafetyReport, check_lora_on_checkpoint, check_output_complete
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

_SHOWN_GROUPS = 4


def lora_findings(prepared: Prepared) -> tuple[Finding, ...]:
    """The findings about the LoRAs, one list for all of them, with repeats removed."""
    findings: list[Finding] = []
    for item in prepared.loras:
        report = check_lora_on_checkpoint(item.as_stated, prepared.checkpoint, item.entry.weights)
        # The bake words the remap warning itself (it knows how the blocks are moved)
        findings += (f for f in report.findings if f.code is not Code.LORA_WILL_BE_REMAPPED)
        findings += _remap_findings(prepared, item)
        findings += _unverified_findings(item)
    findings += _repeat_findings(prepared)
    seen: set[tuple[Code, str]] = set()
    unique = []
    for finding in findings:  # a Turbo checkpoint would be reported once per LoRA
        if (finding.code, finding.message) not in seen:
            seen.add((finding.code, finding.message))
            unique.append(finding)
    return tuple(unique)


def _remap_findings(prepared: Prepared, item: PreparedLora) -> list[Finding]:
    """The remap in memory, or the note of a generation that came from the stamp or a guess."""
    path = item.entry.header.path
    notes = [text.rstrip(".") for text in item.origin.warnings]
    if not item.remapped:
        if not notes or item.origin.assumed:  # a guess that needs no remap changes nothing
            return []
        return [
            warning(
                Code.LORA_GENERATION_NOTE,
                message(
                    path,
                    ". ".join(notes),
                    "Check that this is the generation the LoRA was made for",
                ),
                Reliability.TO_VERIFY,
            )
        ]
    target = prepared.checkpoint.model.block_count
    variant = prepared.checkpoint.model.variant
    doubt = (
        f"; the checkpoint is the {variant.label}, which changed 35 of its 52 blocks, so the "
        "LoRA probably fits it worse than the other generations"
        if variant is not None
        else ""
    )
    certain = (
        f"The mapping is certain; how well the LoRA works on the larger model is to verify{doubt}"
    )
    if item.origin.assumed:  # the file does not say: the smallest generation that fits is a guess
        head = (
            f"made for {item.made_for} blocks (a guess from its blocks: the file does not say), "
            f"remapped to {target} for this bake. If the LoRA was made for a larger model, give "
            "its real generation (source_blocks) or the result lands on the wrong layers"
        )
        parts = [head, certain]
    else:  # given, or from the stamp: its own notes say where it came from
        parts = [f"made for {item.made_for} blocks, remapped to {target} for this bake", certain]
        parts += notes
    return [
        warning(
            Code.LORA_WILL_BE_REMAPPED,
            message(
                path,
                ". ".join(parts),
                "Generate a test image with and without the LoRA before trusting the result",
            ),
            Reliability.TO_VERIFY,
        )
    ]


def _unverified_findings(item: PreparedLora) -> list[Finding]:
    """The DiT modules outside the main blocks: applied as ComfyUI does, never seen working."""
    groups: dict[str, int] = {}
    for module in item.identified.parsed.modules:
        if not module.target.verified:
            groups[module.target.group] = groups.get(module.target.group, 0) + 1
    if not groups:
        return []
    total = sum(groups.values())
    listed = ", ".join(
        f"{group}: {count}" for group, count in sorted(groups.items())[:_SHOWN_GROUPS]
    )
    noun = "module" if total == 1 else "modules"
    return [
        warning(
            Code.LORA_UNVERIFIED_MODULES,
            message(
                item.entry.header.path,
                f"{total} {noun} of this LoRA are outside the main blocks ({listed}); they are "
                "applied like the others, as ComfyUI does, but no loader was verified to apply "
                "them for Anima",
                "Generate a test image with and without the LoRA before trusting the result",
            ),
            Reliability.PROBABLE,
        )
    ]


def _identity(path: Path) -> tuple[int, int] | Path:
    try:
        info = os.stat(path)
    except OSError:
        return Path(os.path.abspath(path))
    return (info.st_dev, info.st_ino)


def _repeat_findings(prepared: Prepared) -> list[Finding]:
    """A warning for each LoRA file given more than once (links and the same path included)."""
    first: dict[object, Path] = {}
    counts: dict[object, int] = {}
    for item in prepared.loras:
        key = _identity(item.entry.header.path)
        first.setdefault(key, item.entry.header.path)
        counts[key] = counts.get(key, 0) + 1
    return [
        warning(
            Code.SAME_FILE_TWICE,
            message(
                first[key],
                f"this LoRA was given {count} times, so its updates add up (as a higher "
                "strength would, or the different block weights of each time)",
                "Remove the repeated one if that is not what you want",
            ),
        )
        for key, count in counts.items()
        if count > 1
    ]


def name_findings(prepared: Prepared) -> tuple[Finding, ...]:
    """A warning for each file whose name is recorded in the recipe in another form."""
    paths = [prepared.checkpoint.header.path, *(i.entry.header.path for i in prepared.loras)]
    found = (name_finding(path) for path in dict.fromkeys(paths))
    return tuple(finding for finding in found if finding is not None)


def complete_findings(plan: BakePlan) -> SafetyReport:
    """An error unless the output keeps every tensor of the checkpoint (llm_adapter included)."""
    model = plan.prepared.checkpoint.model
    return check_output_complete(model.profile, model, plan.canonical_keys)
