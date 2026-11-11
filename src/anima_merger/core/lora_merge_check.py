"""The findings of `check_lora_merge`, from headers and parsed LoRAs alone (no tensor data).

They are what the LoRAs make worth telling when they are merged: the Turbo warnings, the remap
in memory of a LoRA made for fewer blocks than the target (or the note of a generation that came
from the stamp or a guess), modules outside the main blocks that no loader was verified to
apply, the text encoder part (merged and not verified on Anima, or left out by the option), the
same file given more than once, and the names the recipe stores in another form.
"""

from anima_merger.core.lora_findings import (
    TEST_ADVICE,
    remap_findings,
    repeat_findings,
    unique_findings,
    unverified_findings,
)
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.lora_merge_request import LoraMergeRequest
from anima_merger.core.lora_merge_result import MERGE_PURPOSE, MergePurpose
from anima_merger.core.merge_recipe import name_finding
from anima_merger.core.messages import message
from anima_merger.core.safety_turbo import lora_turbo_findings
from anima_merger.core.safety_types import Code, Finding, Reliability, warning


def merge_lora_findings(
    request: LoraMergeRequest, prepared: PreparedMerge, purpose: MergePurpose = MERGE_PURPOSE
) -> tuple[Finding, ...]:
    """The findings about the LoRAs, one list for all of them, with repeats removed."""
    findings: list[Finding] = []
    for item in prepared.loras:
        path = item.entry.header.path
        findings += lora_turbo_findings(item.as_stated)
        findings += remap_findings(
            path,
            item.origin,
            remapped=item.remapped,
            target=prepared.target_blocks,
            variant=None,
            operation="merge",
        )
        findings += unverified_findings(path, item.source.parsed)
    findings += _text_encoder_findings(request, prepared, purpose)
    findings += repeat_findings([item.entry.header.path for item in prepared.loras])
    return unique_findings(findings)


def _text_encoder_findings(
    request: LoraMergeRequest, prepared: PreparedMerge, purpose: MergePurpose
) -> list[Finding]:
    """One finding for each LoRA that has a text encoder part, naming its file once."""
    findings: list[Finding] = []
    resize = purpose.operation == "lora_resize"
    for item in prepared.loras:
        modules = len(item.source.parsed.text_encoder_modules)
        if not modules:
            continue
        path = item.entry.header.path
        if request.include_text_encoder:
            findings.append(
                warning(
                    Code.MERGE_TEXT_ENCODER_UNVERIFIED,
                    message(
                        path,
                        f"this LoRA has a text encoder part ({modules} modules, keys starting "
                        "with lora_te_). "
                        + (
                            "It is resized with the same rule as the rest"
                            if resize
                            else "It is merged like the rest, with the strength of each "
                            "LoRA alone (block weights belong to the DiT)"
                        )
                        + ", but no loader was verified to apply a text encoder part for "
                        "Anima, so it may do nothing or something different",
                        f"Keep the original {'LoRA' if resize else 'LoRAs'} for the text encoder, "
                        "or leave the text encoder part out of the "
                        f"{'resize' if resize else 'merge'}, if you are not sure. " + TEST_ADVICE,
                    ),
                    Reliability.TO_VERIFY,
                )
            )
        else:
            findings.append(
                warning(
                    Code.LORA_HAS_TEXT_ENCODER,
                    message(
                        path,
                        f"this LoRA has a text encoder part ({modules} modules) that you asked "
                        f"to leave out, so the {'resized' if resize else 'merged'} LoRA has none",
                        "Keep the original LoRAs for the text encoder part, or "
                        f"{'resize' if resize else 'merge'} it too",
                    ),
                )
            )
    return findings


def name_findings(prepared: PreparedMerge) -> tuple[Finding, ...]:
    """A warning for each file whose name is recorded in the recipe in another form."""
    paths = dict.fromkeys(item.entry.header.path for item in prepared.loras)
    found = (name_finding(path) for path in paths)
    return tuple(finding for finding in found if finding is not None)
