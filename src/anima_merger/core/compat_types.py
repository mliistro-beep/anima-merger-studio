"""The results of `check_compatibility`: frozen, plain data (str, int, float, tuples), no torch.

Everything is a number measured on the weights (certain) or a judgement made from those numbers
with thresholds that are still to verify on Anima. Fields are ready for JSON, CSV and the heatmap
of the GUI. LoRAs are named by their position in the request (`a` and `b` are indexes into
`CompatReport.loras`); the names are already escaped and shortened.

Measures of a pair, over the modules of one cell (a block, a component, the whole DiT):

- `cosine`: the energy-weighted cosine of the two updates, sum of the inner products over the
  square root of the product of the summed energies, on the modules both LoRAs have; the signs
  of the strengths are in it (None when a side has no energy there);
- `overlap`: how much of the output directions of the weaker LoRA lie inside those of the other,
  0 to 1, averaged over the modules with the weight of the weaker energy; `chance` is what two
  unrelated directions would give (None when there is nothing to measure); `overlap_adjusted`
  is the overlap above chance, (overlap - chance) / (1 - chance) clamped to 0..1: the traffic
  light uses it, because in a module with few output dimensions even unrelated directions
  overlap a lot;
- `strength_ratio`: the norm of the sum of the two updates over the larger of the two norms,
  over all the modules the two LoRAs have in the cell (1 to 2 for same-sign updates).
"""

from dataclasses import dataclass
from enum import StrEnum

from anima_merger.core.safety_types import Finding, Reliability


class Light(StrEnum):
    """The traffic light of a measure or a pair."""

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


LIGHT_ORDER: dict[Light, int] = {Light.GREEN: 0, Light.YELLOW: 1, Light.RED: 2}


def worst_light(lights: "list[Light] | tuple[Light, ...]") -> Light:
    """The most serious light (green when there are none)."""
    return max(lights, key=LIGHT_ORDER.__getitem__, default=Light.GREEN)


@dataclass(frozen=True)
class LoraFacts:
    """What the check found about one LoRA, with its strength and block weights applied."""

    index: int
    name: str
    made_for_blocks: int  # the generation the LoRA was made for
    remapped: bool  # True when its blocks were moved in memory to the target generation
    strength: float
    dit_modules: int  # modules measured (with a weight and an update)
    dit_energy: float  # squared norm of the whole DiT update
    dit_norm: float
    text_encoder_modules: int
    text_encoder_energy: float
    kv_energy: float  # in cross_attn k_proj and v_proj: the modules that read the prompt
    kv_share: float  # of the DiT energy
    adaln_modules: int
    adaln_energy: float
    adaln_share: float
    likely_triggers: tuple[str, ...]  # lowercase; probable only (see lora_tags)


@dataclass(frozen=True)
class PairMeasures:
    """The measures of a pair in one cell; see the module text."""

    modules: int  # modules both LoRAs have in the cell
    norm_a: float  # norm of the update of A over all its modules in the cell
    norm_b: float
    cosine: float | None
    overlap: float | None
    chance: float | None
    overlap_adjusted: float | None
    strength_ratio: float | None


@dataclass(frozen=True)
class BlockRow:
    """A pair in one block. `significant` is True when both LoRAs have a real share of their
    energy there; the lights are None where the block is not significant or the measure is."""

    block: int
    share_a: float  # of the DiT energy of A
    share_b: float
    significant: bool
    measures: PairMeasures
    cosine_light: Light | None
    overlap_light: Light | None
    strength_light: Light | None


@dataclass(frozen=True)
class ComponentRow:
    """A pair in one component (self_attn, cross_attn, mlp, adaln) or group outside the blocks."""

    component: str
    measures: PairMeasures


@dataclass(frozen=True)
class PromptReading:
    """How much the two LoRAs change the modules that read the prompt (cross_attn k and v)."""

    share_a: float  # of the DiT energy of A
    share_b: float
    measures: PairMeasures  # on those modules only


@dataclass(frozen=True)
class Reason:
    """Why a light is not green: the measure, the worst value, and where.

    `pair` is None for the sum of all the LoRAs. `blocks` are the blocks that have the light
    (empty when only the whole-DiT value has it). `text` is plain words with the reliability.
    """

    pair: tuple[int, int] | None
    measure: str  # "cosine", "overlap" or "strength"
    light: Light
    value: float
    blocks: tuple[int, ...]
    text: str


@dataclass(frozen=True)
class PairResult:
    """Everything measured about two LoRAs together."""

    a: int
    b: int
    name_a: str
    name_b: str
    total: PairMeasures  # the whole DiT
    blocks: tuple[BlockRow, ...]
    components: tuple[ComponentRow, ...]
    prompt: PromptReading
    text_encoder: PairMeasures | None  # None when no module is in both LoRAs
    modules_only_a: int
    modules_only_b: int
    light: Light
    reasons: tuple[Reason, ...]
    verdict: str
    total_cosine_light: Light | None = None  # the lights of the whole DiT (see compat_verdict)
    total_overlap_light: Light | None = None  # judged on the overlap above chance
    total_strength_light: Light | None = None


@dataclass(frozen=True)
class CombinedBlock:
    """The sum of all the LoRAs in one block."""

    block: int
    strength_ratio: float | None  # norm of the sum over the largest single norm
    # norm of the sum over the norm of the base tensors the LoRAs change (see `Combined`)
    relative_to_touched_base: float | None
    light: Light | None  # None where fewer than two LoRAs have a real share of their energy


@dataclass(frozen=True)
class Combined:
    """The sum of all the updates (a check of three or more LoRAs, or one with a base).

    For three or more LoRAs the strength limits are those of a pair times sqrt(N / 2), so that
    orthogonal LoRAs (a sum of sqrt(N) times the strongest) stay green at any N; to verify on
    Anima. `light` is the worst of `total_light` and the lights of the blocks.

    `relative_to_touched_base` is the norm of the sum of the updates over the norm of the base
    tensors OF THE MODULES SOME LORA CHANGES, not of the whole checkpoint (the weights no LoRA
    touches are left out of the denominator). It is partial when `base_unread_modules` is above
    0: that many modules were changed by a LoRA but their base tensor could not be read (a
    problem is listed), and they are left out of both sides. None without a base.
    """

    strength_ratio: float | None
    relative_to_touched_base: float | None
    base_norm: float | None  # norm of the base tensors the LoRAs touch
    base_unread_modules: int
    blocks: tuple[CombinedBlock, ...]
    total_light: Light | None
    light: Light


@dataclass(frozen=True)
class ModuleProblem:
    """A module that could not be measured; it is left out of the sums."""

    lora: int  # position of the LoRA; -1 for the base checkpoint
    name: str
    module: str
    problem: str


@dataclass(frozen=True)
class Suggestion:
    """A practical step. `kind`: "lower_strength", "limit_blocks", "distinct_triggers" or
    "fix_conflict" (`lora` is the LoRA to fix and `other` the one that stays).

    `lora` is the LoRA to change and `other` the one it collides with (-1: all the others, for a
    sum of three or more); `strength` the strength to use (lower_strength; None when no value is
    given or none is enough), `blocks` the blocks to keep it out of and `weights_text` the
    block weights in the syntax of the app (limit_blocks).
    """

    kind: str
    lora: int
    other: int
    text: str
    reliability: Reliability
    strength: float | None = None
    blocks: tuple[int, ...] = ()
    weights_text: str | None = None


@dataclass(frozen=True)
class CompatReport:
    """The result of a compatibility check; see `core.compat`."""

    target_blocks: int
    loras: tuple[LoraFacts, ...]
    pairs: tuple[PairResult, ...]
    combined: Combined
    light: Light
    reasons: tuple[Reason, ...]
    suggestions: tuple[Suggestion, ...]
    findings: tuple[Finding, ...]
    problems: tuple[ModuleProblem, ...]
    modules_measured: int
    base_given: bool = False  # a base checkpoint was part of the request
