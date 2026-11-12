"""What a LoRA extraction is asked to do: the difference of two checkpoints, as a LoRA.

A `LoraExtractRequest` is immutable and checked when it is made. It holds the header of the base
checkpoint A and of the tuned checkpoint B (the LoRA gives `B - A` when it is added to A), the
`RankRule` that sets the rank of each module and the options of the output.

`include` says which groups of modules the LoRA covers (`ExtractGroup`): by default the ten
attention and MLP modules of every block, the ones every Anima LoRA trained so far has; the six
adaLN modules of every block and the modules of the llm_adapter can be added. The text encoder
is never part of it (a checkpoint holds none).

The rank rule is a fixed rank (the default is 32) or `sv_ratio` or `sv_fro`, which need only the
largest singular values of each module. `sv_cumulative` and `sv_knee` need every singular value
of the module, and an extraction at a low rank never has them: they are refused here, with the
advice to extract at a high rank and to reduce it afterwards with the LoRA resize, which finds
them exactly. `file_format` is the format of the output (kohya or PEFT); `precision` None keeps
the stored type of the weights of B (fp8 is not allowed: the values of a LoRA are too small for
it); `hash_sources` computes the SHA-256 of both checkpoints for the recipe.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, get_args

from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.lora_extract_errors import InvalidLoraExtractRequest, RuleNeedsWholeSpectrum
from anima_merger.core.lora_format.model import LoraFileFormat
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.precision import Precision

DEFAULT_EXTRACT_RANK: Final = 32
_HIGH_RANK: Final = 128
_FORMATS: tuple[str, ...] = get_args(LoraFileFormat)


class ExtractGroup(StrEnum):
    """A group of modules the extracted LoRA can cover."""

    ATTN_MLP = "attn_mlp"  # self and cross attention q/k/v/output and the two MLP linears
    ADALN = "adaln"  # the six adaLN modulation linears of every block
    LLM_ADAPTER = "llm_adapter"  # the linears of the llm_adapter


DEFAULT_GROUPS: Final = frozenset({ExtractGroup.ATTN_MLP})
_WHOLE_SPECTRUM: Final = (RankMethod.SV_CUMULATIVE, RankMethod.SV_KNEE)


def _default_rule() -> RankRule:
    return RankRule(RankMethod.FIXED, None, DEFAULT_EXTRACT_RANK)


@dataclass(frozen=True)
class LoraExtractRequest:
    """The inputs and options of one LoRA extraction; see the module text."""

    base: SafetensorsHeader
    tuned: SafetensorsHeader
    rule: RankRule = field(default_factory=_default_rule)
    include: frozenset[ExtractGroup] = DEFAULT_GROUPS
    file_format: LoraFileFormat = "kohya"
    precision: Precision | None = None
    hash_sources: bool = True

    def __post_init__(self) -> None:
        self._check_rule()
        object.__setattr__(self, "include", _groups(self.include))
        if self.file_format not in _FORMATS:
            raise InvalidLoraExtractRequest(
                f"the output format {short_text(self.file_format)} is not known. Choose "
                f"{' or '.join(_FORMATS)}"
            )
        if self.precision is Precision.FP8 or (
            self.precision is not None and not isinstance(self.precision, Precision)
        ):
            raise InvalidLoraExtractRequest(
                "the output precision of a LoRA must be fp32, bf16 or fp16, or none to keep the "
                "type of the weights of the tuned checkpoint: the values of a LoRA are too "
                "small for fp8"
            )
        if not isinstance(self.hash_sources, bool):
            raise InvalidLoraExtractRequest(
                f"hash_sources must be true or false, not {short_text(self.hash_sources)}. "
                "Choose whether the recipe records the hash of both checkpoints"
            )

    def _check_rule(self) -> None:
        rule = self.rule
        if not isinstance(rule, RankRule):
            raise InvalidLoraExtractRequest(
                f"the rank rule must be a RankRule, not {short_text(rule)}. Build it with "
                "RankRule(method, param, max_rank)"
            )
        if rule.method in _WHOLE_SPECTRUM:
            raise RuleNeedsWholeSpectrum(
                f"the rank rule {rule.method.value} needs the whole spectrum of singular values "
                "of each module, and an extraction at a low rank only finds the largest ones. "
                f"Extract at a high rank (for example rank {_HIGH_RANK}) and then reduce the "
                f"LoRA with the LoRA resize (lora-resize) and {rule.method.value}, which "
                "computes it exactly. Or choose a fixed rank, sv_ratio or sv_fro here"
            )


def _groups(value: object) -> frozenset[ExtractGroup]:
    choices = ", ".join(group.value for group in ExtractGroup)
    if isinstance(value, str) or not isinstance(value, frozenset | set | list | tuple):
        raise InvalidLoraExtractRequest(
            f"the groups of modules must be a collection, not {short_text(value)}. "
            f"Choose among: {choices}"
        )
    found: set[ExtractGroup] = set()
    for item in value:
        match = [group for group in ExtractGroup if group.value == item]
        if not match:
            raise InvalidLoraExtractRequest(
                f"the group of modules {short_text(item)} is not known. Choose among: {choices}"
            )
        found.add(match[0])
    if not found:
        raise InvalidLoraExtractRequest(
            f"no group of modules was chosen, so the LoRA would be empty. Choose at least one of: "
            f"{choices}"
        )
    return frozenset(found)
