"""Prompt reading and global look: trigger words and adaLN, as facts and findings (no torch).

- Prompt reading: the share of a LoRA's DiT energy in cross_attn k_proj and v_proj is in
  `LoraFacts.kv_share`; the pair measures on those modules are in `PromptReading`. Trigger
  candidates come from the training metadata (`core.lora_tags`): a "likely trigger" is a tag in
  almost every caption that also appears in the name of the LoRA. Two LoRAs with the same likely
  trigger (case-insensitive) are reported: PROBABLE at most, since nothing in a file says which
  tag the author meant.
- Global look: the adaLN modulation modules scale and shift whole layers, so a LoRA that changes
  them may impose its look on the others. That is a hypothesis, to verify on Anima; it is
  reported when more than one LoRA has adaLN modules with a share of its energy of at least
  `ADALN_NEGLIGIBLE_SHARE`.
"""

from collections.abc import Sequence
from typing import Final

from anima_merger.core.compat_types import LoraFacts
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_tags import TagsInfo, read_tags
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

ADALN_NEGLIGIBLE_SHARE: Final = 0.01


def likely_triggers(header: SafetensorsHeader) -> tuple[str, ...]:
    """The likely trigger words of a LoRA from its metadata, lowercase, sorted, without repeats."""
    return triggers_of(read_tags(header.metadata, header.path.name))


def triggers_of(tags: TagsInfo) -> tuple[str, ...]:
    """The likely trigger words among the candidates of `tags` (as `likely_triggers`)."""
    return tuple(sorted({c.tag.lower() for c in tags.candidates if c.kind == "likely_trigger"}))


def shared_triggers(a: LoraFacts, b: LoraFacts) -> tuple[str, ...]:
    return tuple(sorted(set(a.likely_triggers) & set(b.likely_triggers)))


def trigger_findings(facts: Sequence[LoraFacts]) -> list[Finding]:
    """One finding for each trigger word that two or more LoRAs probably have."""
    owners: dict[str, list[str]] = {}
    for item in facts:
        for tag in item.likely_triggers:
            owners.setdefault(tag, []).append(item.name)
    return [
        warning(
            Code.COMPAT_SAME_TRIGGER,
            f"the LoRAs {', '.join(names)} probably have the same trigger word {tag!r} (from "
            "their training metadata: not certain). With one prompt both would be called and "
            "their subjects or styles may fuse. Use distinct trigger words if you can, and "
            "check with a test image",
            Reliability.PROBABLE,
        )
        for tag, names in owners.items()
        if len(names) > 1
    ]


def adaln_findings(facts: Sequence[LoraFacts]) -> list[Finding]:
    """A finding when more than one LoRA has a non-negligible share in the adaLN modules."""
    having = [f for f in facts if f.adaln_share >= ADALN_NEGLIGIBLE_SHARE]
    if len(having) < 2:
        return []
    listed = ", ".join(f"{f.name} ({f.adaln_share:.1%})" for f in having)
    return [
        warning(
            Code.COMPAT_ADALN_SEVERAL,
            f"more than one LoRA changes the adaLN modules, which set the global look of the "
            f"image: {listed}. The shares are measured (certain); that they make one LoRA impose "
            "its look on the others is a hypothesis to verify on Anima. Generate a test image "
            "and, if the look is wrong, lower the one you want to be weaker",
            Reliability.TO_VERIFY,
        )
    ]
