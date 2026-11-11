"""The plan of a LoRA merge, made from headers alone: which modules the output has, and how big.

Every module of every LoRA is looked at once. A DiT module has an effective weight, the strength
of its LoRA times the block weight of the tensor it changes (`effective_weight`); a text encoder
module has the strength alone, because the block weights belong to the DiT. A module whose
weight is 0, or whose alpha is 0 (scale 0), makes no contribution: it is dropped here and counted,
and its factors are never read. A module the block weights say to copy (`None`) is dropped and
counted apart. The contributions that are left are grouped by module of the target generation.

The rank of an output module is the sum of the ranks of its contributions in the `concat` mode
(nothing is lost) and, in the `svd` mode, the requested rank capped by what the update can hold:
`min(rank, sum of ranks, out, in)`. With a dynamic rank rule that is only the most the module can
get (its plan is the largest possible one); the rule picks the rank from the singular values, which
need the factors, and `MergePlan.with_ranks` returns the plan with the ranks it picked.
A module that is in one LoRA only keeps its rank in `concat`.
The output has no alpha tensor in PEFT and an alpha equal to the rank in kohya, so the scale of
every output module is 1 and the scale and sign of each contribution live in the `up` matrix.

The output modules come in the layout order of the target generation (DiT first, then the text
encoder). Their sizes come from the headers and must agree between LoRAs. No tensor data is read.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

from anima_merger.core.arch import LoraTarget, build_text_encoder_profile
from anima_merger.core.io import DTYPE_SIZES, short_text
from anima_merger.core.io_write import PlannedTensor
from anima_merger.core.lora_delta_shapes import check_factor_shapes
from anima_merger.core.lora_delta_weight import effective_weight
from anima_merger.core.lora_format import MAX_LORA_RANK, LoraModule
from anima_merger.core.lora_format.names import ModuleKeyNames, kohya_key_names, peft_key_names
from anima_merger.core.lora_merge_errors import (
    FormatCannotHoldTextEncoder,
    LoraSizesDiffer,
    NothingToMerge,
    RankTooLarge,
    UnsupportedStoredType,
)
from anima_merger.core.lora_merge_prepare import PreparedMerge, PreparedMergeLora
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeMode
from anima_merger.core.lora_rank_rules import RankRule
from anima_merger.core.messages import message
from anima_merger.core.precision import Precision

ALPHA_DTYPE = "F32"  # the alpha tensors of a kohya output: tiny, and exact for any rank
_STORED = {
    precision.dtype_name: precision
    for precision in (Precision.FP32, Precision.BF16, Precision.FP16)
}


@dataclass(frozen=True)
class Contribution:
    """One module of one LoRA that goes into an output module."""

    source_index: int  # position of the LoRA in the request
    module: LoraModule
    weight: float  # strength times the block weight; never 0

    @property
    def factor(self) -> float:
        """What the `up` matrix of the module is multiplied by: weight * alpha / rank."""
        return self.weight * self.module.scale


@dataclass(frozen=True)
class ModulePlan:
    """One module of the output: where it comes from and its size."""

    target: LoraTarget
    contributions: tuple[Contribution, ...]
    out_features: int
    in_features: int
    rank: int

    @property
    def full_rank(self) -> int:
        """The sum of the ranks of the contributions: the rank `concat` gives."""
        return sum(item.module.rank for item in self.contributions)

    @property
    def lossless_rank(self) -> int:
        """The rank at which the update is kept whole."""
        return min(self.full_rank, self.out_features, self.in_features)

    @property
    def truncated(self) -> bool:
        """True when the rank is below what the update needs: singular values are dropped."""
        return self.rank < self.lossless_rank

    @property
    def is_text_encoder(self) -> bool:
        return self.target.part == "text_encoder"


@dataclass(frozen=True, eq=False)
class MergePlan:
    """The recognized inputs and the modules of the output, in file order."""

    prepared: PreparedMerge
    modules: tuple[ModulePlan, ...]
    mode: MergeMode
    precision: Precision
    file_format: str
    skipped_weight_zero: int  # contributions with weight 0 or alpha 0, never read
    skipped_copy_weights: int  # contributions the block weights say to copy
    text_encoder_left_out: int  # text encoder modules left out because the option says so
    rule: RankRule | None = None  # the rank rule of the svd mode; None for concat

    @property
    def dynamic(self) -> bool:
        """True when the ranks of the modules are chosen from their singular values."""
        return self.rule is not None and self.rule.is_dynamic

    def with_ranks(self, ranks: Sequence[int]) -> "MergePlan":
        """The same plan with these ranks, one per module in order; the sizes follow."""
        modules = tuple(
            replace(module, rank=rank) for module, rank in zip(self.modules, ranks, strict=True)
        )
        return replace(self, modules=modules)

    def key_names(self, module: ModulePlan) -> ModuleKeyNames:
        """The keys of an output module in the format of the file."""
        if self.file_format == "peft":
            return peft_key_names(module.target)
        return kohya_key_names(module.target)

    @cached_property
    def planned(self) -> tuple[PlannedTensor, ...]:
        dtype = self.precision.dtype_name
        planned: list[PlannedTensor] = []
        for module in self.modules:
            keys = self.key_names(module)
            if keys.alpha is not None:
                planned.append(PlannedTensor(keys.alpha, ALPHA_DTYPE, ()))
            planned.append(PlannedTensor(keys.down, dtype, (module.rank, module.in_features)))
            planned.append(PlannedTensor(keys.up, dtype, (module.out_features, module.rank)))
        return tuple(planned)

    @cached_property
    def data_bytes(self) -> int:
        """The bytes of tensor data the output will hold."""
        return sum(DTYPE_SIZES[item.dtype] * math.prod(item.shape) for item in self.planned)

    @property
    def text_encoder_modules(self) -> int:
        return sum(module.is_text_encoder for module in self.modules)

    @property
    def paths(self) -> tuple[Path, ...]:
        """The distinct LoRA files, in order."""
        return tuple(dict.fromkeys(item.entry.header.path for item in self.prepared.loras))


def build_merge_plan(request: LoraMergeRequest, prepared: PreparedMerge) -> MergePlan:
    """The modules of the merge. Raises LoraSizesDiffer, RankTooLarge, NothingToMerge,
    FormatCannotHoldTextEncoder and UnsupportedStoredType (the messages say what to do)."""
    found = _Contributions()
    for index, item in enumerate(prepared.loras):
        _collect(found, request, index, item)
    if request.file_format == "peft" and any(part == "text_encoder" for part, _ in found.targets):
        raise FormatCannotHoldTextEncoder(
            "the PEFT format has no text encoder part, and the merged LoRA would have one "
            "(modules whose keys start with lora_te_). Choose the kohya format, or leave the "
            "text encoder part out (include_text_encoder off)"
        )
    order = _layout_order(prepared)
    modules = tuple(
        _module_plan(request, prepared, found, key)
        for key in sorted(found.by_module, key=order.__getitem__)
    )
    if not modules:
        raise NothingToMerge(
            "no module is left to write: every module has weight 0 (a strength or block weight "
            "of 0, or an alpha of 0) or is left out by the options. Give at least one LoRA a "
            "strength and block weights above 0"
        )
    return MergePlan(
        prepared,
        modules,
        request.mode,
        _output_precision(request, prepared),
        request.file_format,
        found.zero,
        found.copied,
        found.left_out,
        request.rule,
    )


@dataclass
class _Contributions:
    """What `_collect` gathers while it runs: the only mutable object of this module."""

    by_module: dict[tuple[str, str], list[Contribution]] = field(default_factory=dict)
    targets: dict[tuple[str, str], LoraTarget] = field(default_factory=dict)
    zero: int = 0
    copied: int = 0
    left_out: int = 0


def _collect(
    found: _Contributions, request: LoraMergeRequest, index: int, item: PreparedMergeLora
) -> None:
    source = item.source
    for module in source.parsed.modules:
        weight = effective_weight(source.strength, source.weights, module.target)
        _add(found, index, module, weight)
    if not request.include_text_encoder:
        found.left_out += len(source.parsed.text_encoder_modules)
        return
    for module in source.parsed.text_encoder_modules:
        _add(found, index, module, float(source.strength))


def _add(found: _Contributions, index: int, module: LoraModule, weight: float | None) -> None:
    if weight is None:
        found.copied += 1
    elif weight == 0.0 or module.scale == 0.0:
        found.zero += 1
    else:
        key = (module.target.part, module.target.module)
        found.targets.setdefault(key, module.target)
        found.by_module.setdefault(key, []).append(Contribution(index, module, weight))


def _layout_order(prepared: PreparedMerge) -> dict[tuple[str, str], int]:
    """The place of every module key in the layout of the target: the DiT, then the text encoder."""
    dit = [("dit", module) for module in prepared.profile.lora_targets]
    te = [("text_encoder", module) for module in build_text_encoder_profile().lora_targets]
    return {key: place for place, key in enumerate([*dit, *te])}


def _module_plan(
    request: LoraMergeRequest,
    prepared: PreparedMerge,
    found: _Contributions,
    key: tuple[str, str],
) -> ModulePlan:
    contributions = tuple(found.by_module[key])
    out_features, in_features = _sizes(prepared, key[1], contributions)
    full = sum(item.module.rank for item in contributions)
    rule = request.rule
    if rule is None:  # the concat mode
        if full > MAX_LORA_RANK:
            raise RankTooLarge(_too_large(prepared, key[1], contributions, full))
        rank = full
    else:
        rank = min(rule.max_rank, full, out_features, in_features)
    return ModulePlan(found.targets[key], contributions, out_features, in_features, rank)


def _sizes(
    prepared: PreparedMerge, module: str, contributions: tuple[Contribution, ...]
) -> tuple[int, int]:
    """(out, in) of a module, the same in every LoRA that has it."""
    seen: list[tuple[tuple[int, int], Path]] = []
    for item in contributions:
        header = prepared.loras[item.source_index].entry.header
        down = header.tensors[item.module.down_key].shape
        up = header.tensors[item.module.up_key].shape
        check_factor_shapes(down, up, rank=item.module.rank, path=header.path, module=module)
        seen.append(((up[0], down[1]), header.path))
    (first, first_path), *rest = seen
    for other, other_path in rest:
        if other != first:
            raise LoraSizesDiffer(
                message(
                    other_path,
                    f"the module {short_text(module)} is {other[0]} x {other[1]} here and "
                    f"{first[0]} x {first[1]} in {str(first_path)!r}, so the two LoRAs were "
                    "made for models of different sizes",
                    "Merge only LoRAs made for the same Anima model",
                )
            )
    return first


def _too_large(
    prepared: PreparedMerge, module: str, contributions: tuple[Contribution, ...], full: int
) -> str:
    path = prepared.loras[contributions[0].source_index].entry.header.path
    return message(
        path,
        f"the merged module {short_text(module)} would have rank {full}, above the {MAX_LORA_RANK} "
        "a LoRA file may hold, because the ranks of the LoRAs add up in the concat mode",
        "Use the svd mode with a smaller rank, or merge fewer LoRAs at a time",
    )


def _output_precision(request: LoraMergeRequest, prepared: PreparedMerge) -> Precision:
    """The precision asked for, else the one the factors of the first LoRA are stored in."""
    if request.precision is not None:
        return request.precision
    first = prepared.loras[0]
    parsed = first.source.parsed
    module = (*parsed.modules, *parsed.text_encoder_modules)[0]
    dtype = first.entry.header.tensors[module.up_key].dtype
    if dtype not in _STORED:
        raise UnsupportedStoredType(
            message(
                first.entry.header.path,
                f"the factors of this LoRA are stored as {dtype}, a type the merge cannot write "
                "back",
                "Choose an output precision (fp32, bf16 or fp16)",
            )
        )
    return _STORED[dtype]
