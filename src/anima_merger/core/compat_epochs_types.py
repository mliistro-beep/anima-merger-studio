"""The results of `compare_epochs`: frozen, plain data (str, int, float, tuples), no torch.

Numbers are measured on the weights (certain); signals and candidates are judgements made from
them with thresholds to verify on Anima (`core.compat_epochs_thresholds`). Epochs are named by
their position in the ordered list (0 is the first, the last is the final one); the names are
already escaped and shortened. Per-epoch tuples (`norms`, `shares`) are in the same order.

Facts of an epoch k, over the whole DiT (the text encoder modules are only in
`text_encoder_norm`):

- `norm`: the norm of its update; `growth` the relative growth of the norm from the previous
  epoch, in `growth_unit` ("per_1000_steps" when every epoch has a step count and they strictly
  rise, else "per_epoch"; one unit for all the epochs of a report, never mixed);
- `movement`: ||dW_k - dW_(k-1)|| / ||dW_(k-1)||: how much the update changed since the previous
  epoch;
- `cosine_previous`, `cosine_final`: the cosine of the update with the previous and the final one;
- `strength_equivalent_final`: <dW_k, dW_final> / ||dW_final||^2, "the final epoch at this strength
  is about epoch k" (probable; None when the direction is not that of the final epoch);
- `relative_to_base`: the norm of the update over the norm of the base weights it changes, as a
  plain number (a judgement on it would need data this app does not have yet).
"""

from dataclasses import dataclass

from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.safety_types import Finding, Reliability

GROWTH_PER_1000_STEPS = "per_1000_steps"
GROWTH_PER_EPOCH = "per_epoch"

ADVICE = (
    "Do not use two epochs of the same LoRA together: they add up the same direction, so the "
    "result is a stronger version of that LoRA (the normal compatibility check shows them red). "
    "Pick one epoch, or one epoch at a different strength."
)
CANDIDATES_NOTE = (
    "The candidates come from the weights alone, which do not tell the quality of the images: "
    "generate previews of them to choose (to verify on Anima)."
)


@dataclass(frozen=True)
class EpochRow:
    """One epoch and its facts; see the module text."""

    position: int
    name: str
    epoch: int | None
    steps: int | None
    norm: float
    text_encoder_norm: float
    growth: float | None
    growth_unit: str | None
    movement: float | None
    cosine_previous: float | None
    cosine_final: float | None
    strength_equivalent_final: float | None
    relative_to_base: float | None


@dataclass(frozen=True)
class EpochBlockRow:
    """One main block in every epoch: its norm and its share of the total energy."""

    block: int
    norms: tuple[float, ...]
    shares: tuple[float, ...]


@dataclass(frozen=True)
class EpochComponentRow:
    """A component (self_attn, cross_attn, mlp, adaln) or a group outside the blocks."""

    component: str
    norms: tuple[float, ...]


@dataclass(frozen=True)
class GrowingBlock:
    """A block whose norm grew from the first to the last epoch: the ratio of the two."""

    block: int
    ratio: float
    first_norm: float
    last_norm: float


@dataclass(frozen=True)
class EpochSignal:
    """A sign of overcooking. `kind`: "growth_without_direction" or "concentrated_growth";
    `epochs` and `blocks` say where; `value` is the worst measured value, always finite: the
    growth (a fraction, per `EpochRow.growth_unit`) or the rise of the share of a block (a
    ratio, counted from at least the smallest significant share)."""

    kind: str
    epochs: tuple[int, ...]
    blocks: tuple[int, ...]
    value: float
    text: str
    reliability: Reliability


@dataclass(frozen=True)
class EpochCandidate:
    """An epoch worth a preview, with why and, when relevant, the strength to use."""

    position: int
    name: str
    epoch: int | None
    reason: str
    suggested_strength: float | None
    reliability: Reliability


@dataclass(frozen=True)
class EpochsReport:
    """The result of an epoch comparison; see `core.compat_epochs`."""

    target_blocks: int
    criterion: str  # "ss_epoch", "ss_steps", "file_suffix" or "given_order"
    epochs: tuple[EpochRow, ...]
    blocks: tuple[EpochBlockRow, ...]
    components: tuple[EpochComponentRow, ...]
    top_growing: tuple[GrowingBlock, ...]
    signals: tuple[EpochSignal, ...]
    candidates: tuple[EpochCandidate, ...]
    candidates_note: str
    advice: str
    findings: tuple[Finding, ...]
    problems: tuple[ModuleProblem, ...]  # `lora` is the position of the epoch; -1: the base
    modules_measured: int
    base_given: bool
