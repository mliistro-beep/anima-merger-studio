"""The results of `analyze_lora`: frozen, plain data (str, int, float, tuples), no torch.

Everything is built from a LoRA file in up to three layers, so a report can say what comes from
where:

- the HEADER part (always): what the keys, shapes and alpha scalars show: format, generation,
  modules with their rank, alpha and scale, the Turbo sign, the recipe of this app;
- the WEIGHTS part (`LoraAnalysis.weights`, None when the weights were not read, and for LoRA
  variants): the size of the update of each module, measured on the tensors;
- the DECLARED part (`training`, `tags`): what the training tool wrote in the metadata, not
  verified (probable).

Text that comes from the file is already escaped and shortened. Lists a file can make long are
bounded with the exact totals (`NameList`). `ModuleRow` has one field per column of the table
that a later CSV export writes (`MODULE_COLUMNS`).
"""

from dataclasses import dataclass
from typing import Final, Literal, get_args

from anima_merger.core.analyze_types import DtypeCount, MetadataSplit, NameList
from anima_merger.core.lora_tags import TagsInfo
from anima_merger.core.lora_training_info import TrainingInfo
from anima_merger.core.safety_turbo import TurboSign
from anima_merger.core.safety_types import Finding, Reliability

# Where a module sits. "adaln" are the adaLN modulation modules inside the main blocks, "blocks"
# the attention and MLP ones; "other" are x_embedder, t_embedder and final_layer.
GroupName = Literal["blocks", "adaln", "llm_adapter", "other", "text_encoder"]
GROUPS: Final[tuple[GroupName, ...]] = get_args(GroupName)
GenerationHow = Literal["given", "stamp", "guess"]

MODULE_COLUMNS: Final = (
    "module",
    "group",
    "block",
    "component",
    "rank",
    "alpha",
    "scale",
    "norm",
    "energy",
    "effective_rank_90",
    "effective_rank_95",
)


@dataclass(frozen=True)
class GenerationChoice:
    """The generation (number of blocks) the LoRA is read for, and how it was decided.

    `how`: "given" (the caller said), "stamp" (the remap stamp of the file: a default that comes
    from an untrusted file) or "guess" (the smallest generation that holds the blocks of the
    file: a lower bound only, a LoRA of a larger model that touches only low blocks looks the
    same). `flagged` is True for the last two. `notes` are the texts the user should read.
    """

    blocks: int
    label: str
    how: GenerationHow
    flagged: bool
    notes: tuple[str, ...]
    reliability: Reliability


@dataclass(frozen=True)
class ModuleRow:
    """One LoRA module. The measures are None until the weights are read (or when this module
    could not be read: then `problem` says why)."""

    module: str
    group: GroupName
    block: int | None
    component: str | None
    rank: int
    alpha: float
    alpha_source: Literal["tensor", "rank"]
    scale: float  # alpha / rank
    norm: float | None = None  # ||scale * up @ down||_F
    energy: float | None = None  # norm squared
    effective_rank_90: int | None = None  # smallest rank holding 90% of the energy (0: no update)
    effective_rank_95: int | None = None
    problem: str | None = None


@dataclass(frozen=True)
class GroupSummary:
    group: GroupName
    modules: int
    rank_min: int
    rank_max: int


@dataclass(frozen=True)
class RankCount:
    rank: int
    modules: int


@dataclass(frozen=True)
class RankDistribution:
    minimum: int
    median: float
    maximum: int
    counts: tuple[RankCount, ...]  # by rank, ascending


@dataclass(frozen=True)
class DeclaredNetwork:
    """`ss_network_dim` and `ss_network_alpha` of the metadata against the modules.

    `*_matches` is None when the metadata has no (readable) value. The loaders read the shapes
    and the alpha tensors, never these keys. `alpha_min`/`alpha_max` are the alphas applied.
    """

    dim_declared: int | None
    dim_unreadable: bool
    dim_matches: bool | None
    alpha_declared: float | None
    alpha_unreadable: bool
    alpha_matches: bool | None
    alpha_min: float
    alpha_max: float


@dataclass(frozen=True)
class CellRow:
    """One cell of the heatmap: a (block, component) of the main blocks, or a group outside them
    (`target_group` set: llm_adapter, x_embedder, final_layer...; it is the group of the profile,
    not the `GroupName` of a module row). `share` is over the energy of the whole DiT."""

    block: int | None
    component: str | None
    target_group: str | None
    modules: int
    energy: float
    norm: float
    share: float


@dataclass(frozen=True)
class TextEncoderTotals:
    modules: int
    energy: float
    norm: float


@dataclass(frozen=True)
class WeightMeasures:
    """What reading the tensors measured (plain LoRA only).

    The DiT totals and the heatmap `cells` cover every module that could be read; the text
    encoder is apart. A module is negligible when its norm is exactly 0 (these are included,
    and also counted in `zero_modules`) or below `near_zero_threshold` (a fraction of the largest
    module norm of this LoRA).
    """

    block_count: int
    cells: tuple[CellRow, ...]
    dit_modules: int
    dit_energy: float
    dit_norm: float
    text_encoder: TextEncoderTotals
    max_module_norm: float
    near_zero_threshold: float
    zero_modules: int
    negligible: NameList
    unreadable: NameList


@dataclass(frozen=True)
class LoraAnalysis:
    """Everything `analyze_lora` found about one LoRA file.

    For a variant (LoHa, LoKr, DoRA, OFT, LoCon, full differences) only the header facts are
    there: `variants` names them, `modules` is empty and `weights_note` says so.
    """

    file_name: str
    size_bytes: int
    tensor_count: int
    parameter_count: int
    dtypes: tuple[DtypeCount, ...]
    file_format: Literal["kohya", "peft"] | None
    variants: tuple[str, ...]
    anima_modules: int  # modules that resolve to an Anima target (the exact count for plain LoRA)
    generation: GenerationChoice | None
    modules: tuple[ModuleRow, ...]  # DiT first, then the text encoder, in layout order
    groups: tuple[GroupSummary, ...]
    ranks: RankDistribution | None
    network: DeclaredNetwork | None
    turbo: TurboSign | None
    findings: tuple[Finding, ...]
    metadata: MetadataSplit
    training: TrainingInfo
    tags: TagsInfo
    weights: WeightMeasures | None
    weights_note: str | None

    @property
    def is_plain(self) -> bool:
        return not self.variants
