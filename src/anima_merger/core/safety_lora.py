"""Checks of a LoRA against the checkpoint it will be applied to.

Read from the headers and from the parsed LoRA (`IdentifiedLora`): no tensor data. Every function
returns findings and never raises for an expected combination. The strength of several LoRA
together is not checked here.
"""

import math

from anima_merger.core.arch.layout import SIZE_NAMES
from anima_merger.core.lora_format import IdentifiedLora
from anima_merger.core.messages import message
from anima_merger.core.safety_checkpoints import all_shapes
from anima_merger.core.safety_turbo import lora_turbo_findings, turbo_findings
from anima_merger.core.safety_types import (
    Code,
    Finding,
    LoadedCheckpoint,
    Reliability,
    SafetyReport,
    error,
    warning,
)
from anima_merger.core.weights import BlockWeights

_ALPHA_TOLERANCE = 1e-2  # the one of ParsedLora.metadata_alpha_disagrees (BF16 rounding)


def check_lora_on_checkpoint(
    lora: IdentifiedLora,
    checkpoint: LoadedCheckpoint,
    weights: BlockWeights | None = None,
) -> SafetyReport:
    """What is wrong or worth telling when this LoRA is applied to this checkpoint.

    `weights` are the weights the user chose, if known: the adaLN warning needs them, because
    a LoRA without adaLN modules is normal (about 96% of real LoRA) and matters only when the
    user sets an adaLN factor that cannot take effect. A UI can use `ParsedLora.components` to
    disable the adaLN control instead. The Turbo warnings are included: for the checkpoint, and
    for the LoRA itself by its file name or a few metadata keys (probable: a renamed Turbo LoRA
    is not recognized).
    """
    generation = _generation_findings(lora, checkpoint)
    turbo = [*lora_turbo_findings(lora), *turbo_findings([checkpoint])]
    if any(f.code is Code.LORA_GENERATION_TOO_LARGE for f in generation):
        return SafetyReport((*generation, *turbo))  # the rest does not matter: it cannot be used
    findings = [
        *generation,
        *_size_findings(lora, checkpoint),
        *_adaln_findings(lora, weights),
        *_text_encoder_findings(lora),
        *_alpha_findings(lora),
        *turbo,
    ]
    return SafetyReport(tuple(findings))


def _generation_findings(lora: IdentifiedLora, checkpoint: LoadedCheckpoint) -> list[Finding]:
    mine, theirs = lora.generation, checkpoint.model.profile.generation
    path = lora.parsed.path
    if mine.blocks > theirs.blocks:
        return [
            error(
                Code.LORA_GENERATION_TOO_LARGE,
                message(
                    path,
                    f"this LoRA was made for {mine.blocks} blocks ({mine.label}) and the "
                    f"checkpoint has {theirs.blocks} blocks ({theirs.label}): a file made for "
                    f"{mine.blocks} blocks cannot be remapped down to {theirs.blocks} blocks",
                    f"Use a checkpoint of the {mine.blocks}-block generation or larger, or a "
                    f"LoRA made for {theirs.blocks} blocks or fewer",
                ),
            )
        ]
    if mine.blocks == theirs.blocks:
        return []
    variant = checkpoint.model.variant
    doubt = (
        f"; the checkpoint is the {variant.label}, which changed 35 of its 52 blocks, so a LoRA "
        "remapped from fewer blocks probably fits it worse than the other generations (to verify)"
        if variant is not None
        else ""
    )
    return [
        warning(
            Code.LORA_WILL_BE_REMAPPED,
            message(
                path,
                f"this LoRA was made for {mine.blocks} blocks ({mine.label}) and the checkpoint "
                f"has {theirs.blocks} blocks ({theirs.label}): the blocks of the LoRA are mapped "
                "onto the larger model (the mapping between these generations is known). The "
                "generation of a LoRA is only the minimum its highest block shows, and the "
                f"effect on the images is to verify on Anima{doubt}",
                "Generate a test image with and without the LoRA before trusting the result",
            ),
            Reliability.TO_VERIFY,
        )
    ]


def _size_findings(lora: IdentifiedLora, checkpoint: LoadedCheckpoint) -> list[Finding]:
    wanted = checkpoint.model.profile.derive_sizes(all_shapes(checkpoint))
    wrong = [
        f"{SIZE_NAMES[symbol]} {size} in the LoRA against {wanted[symbol]} in the checkpoint"
        for symbol, size in sorted(lora.parsed.sizes.items())
        if symbol in wanted and wanted[symbol] != size
    ]
    if not wrong:
        return []
    return [
        error(
            Code.LORA_SIZES_MISMATCH,
            message(
                lora.parsed.path,
                f"the modules of this LoRA do not fit the checkpoint: {'; '.join(wrong)}",
                "The LoRA was made for a model of another size. Use a LoRA made for the same "
                "Anima generation as the checkpoint",
            ),
        )
    ]


def _adaln_findings(lora: IdentifiedLora, weights: BlockWeights | None) -> list[Finding]:
    if weights is None or not lora.parsed.modules or "adaln" in lora.parsed.components:
        return []
    factor = weights.component_factor("adaln")
    if factor == 1.0:
        return []
    return [
        warning(
            Code.LORA_WITHOUT_ADALN,
            message(
                lora.parsed.path,
                f"this LoRA has no adaLN modules, so the adaLN factor {factor:g} that was set "
                "has no effect on it",
                "Leave the adaLN control at 1: only attention and MLP are changed",
            ),
        )
    ]


def _text_encoder_findings(lora: IdentifiedLora) -> list[Finding]:
    if not lora.parsed.text_encoder_modules:
        return []
    nothing = (
        "; it has no module for the DiT at all, so applying it changes nothing in the checkpoint"
        if not lora.parsed.modules
        else ""
    )
    return [
        warning(
            Code.LORA_HAS_TEXT_ENCODER,
            message(
                lora.parsed.path,
                f"this LoRA has a text encoder part ({len(lora.parsed.text_encoder_modules)} "
                "modules) that does not go into the checkpoint: a checkpoint holds only the "
                f"DiT, so that part is left out{nothing}",
                "Keep the original LoRA for the text encoder part, or use it in the program "
                "that loads the text encoder",
            ),
        )
    ]


def _alpha_findings(lora: IdentifiedLora) -> list[Finding]:
    parsed = lora.parsed
    if not parsed.metadata_alpha_disagrees or parsed.metadata_alpha is None:
        return []
    written = parsed.metadata_alpha
    applied = next(
        m.alpha
        for m in (*parsed.modules, *parsed.text_encoder_modules)
        if not math.isclose(m.alpha, written, rel_tol=_ALPHA_TOLERANCE, abs_tol=0.0)
    )
    return [
        warning(
            Code.ALPHA_METADATA_DISAGREES,
            message(
                parsed.path,
                f"the metadata of this LoRA says ss_network_alpha {written:g}, but its modules "
                f"apply alpha {applied:g} (for example); the loaders (ComfyUI, Krita) use the "
                "alpha of the modules and ignore the metadata, and so does this app",
                "Trust the alpha of the modules, as the other programs do; check with a test "
                "image if the strength looks wrong",
            ),
        )
    ]
