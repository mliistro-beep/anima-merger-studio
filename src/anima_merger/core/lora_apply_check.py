"""The findings of `check_bake`, from headers and parsed LoRAs alone (no tensor data).

They join the checks of a LoRA on a checkpoint (`check_lora_on_checkpoint`: generation too large,
sizes, adaLN factor without adaLN modules, text encoder part left out, alpha in the metadata,
Turbo), what is specific to a bake (the remap in memory, modules not verified on Anima, the same
LoRA more than once, the generation notes of the file) and the names the recipe stores in
another form. A Turbo checkpoint is reported once, not once per LoRA.
"""

from anima_merger.core.lora_apply_plan import BakePlan
from anima_merger.core.lora_apply_prepare import Prepared, PreparedLora
from anima_merger.core.lora_findings import (
    remap_findings,
    repeat_findings,
    unique_findings,
    unverified_findings,
)
from anima_merger.core.merge_recipe import name_finding
from anima_merger.core.safety import SafetyReport, check_lora_on_checkpoint, check_output_complete
from anima_merger.core.safety_types import Code, Finding


def bake_lora_findings(prepared: Prepared) -> tuple[Finding, ...]:
    """The findings about the LoRAs, one list for all of them, with repeats removed."""
    findings: list[Finding] = []
    for item in prepared.loras:
        report = check_lora_on_checkpoint(item.as_stated, prepared.checkpoint, item.entry.weights)
        # The bake words the remap warning itself (it knows how the blocks are moved)
        findings += (f for f in report.findings if f.code is not Code.LORA_WILL_BE_REMAPPED)
        findings += _remap_findings(prepared, item)
        findings += unverified_findings(item.entry.header.path, item.identified.parsed)
    findings += repeat_findings([item.entry.header.path for item in prepared.loras])
    return unique_findings(findings)  # a Turbo checkpoint would be reported once per LoRA


def _remap_findings(prepared: Prepared, item: PreparedLora) -> list[Finding]:
    return remap_findings(
        item.entry.header.path,
        item.origin,
        remapped=item.remapped,
        target=prepared.checkpoint.model.block_count,
        variant=prepared.checkpoint.model.variant,
        operation="bake",
    )


def name_findings(prepared: Prepared) -> tuple[Finding, ...]:
    """A warning for each file whose name is recorded in the recipe in another form."""
    paths = [prepared.checkpoint.header.path, *(i.entry.header.path for i in prepared.loras)]
    found = (name_finding(path) for path in dict.fromkeys(paths))
    return tuple(finding for finding in found if finding is not None)


def complete_findings(plan: BakePlan) -> SafetyReport:
    """An error unless the output keeps every tensor of the checkpoint (llm_adapter included)."""
    model = plan.prepared.checkpoint.model
    return check_output_complete(model.profile, model, plan.canonical_keys)
