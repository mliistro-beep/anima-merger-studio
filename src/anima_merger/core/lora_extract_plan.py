"""The plan of a LoRA extraction, made from headers alone: which modules, their ranks and sizes.

Both checkpoints are recognized (`prepare_extract`): they must be of the same generation, with
the same shapes; the file prefix (`net.` or `model.diffusion_model.`) may differ and a variant
(the Semantic Connector) may be in one only: only the weights the profile lists as LoRA targets
are ever read, and the tensors outside them are left alone.

The modules are the LoRA targets of the profile of the groups the request includes
(`ExtractGroup`), in the layout order of the generation. The rank of a module starts at its cap,
the rank rule's maximum limited by the size of the module (`min(max_rank, out, in)`): with a
fixed rule that is the rank, with a dynamic rule the most the rule may give, and the first pass
over the weights (`core.lora_extract_tensors.measure_modules`) says which modules have no
difference at all (`ModuleMeasure.identical`) and what rank a dynamic rule gives. `with_measures`
returns the plan without the identical modules and with those ranks; the sizes follow.

The output holds, per module, `lora_down` [rank, in], `lora_up` [out, rank] and, in the kohya
format, an `alpha` equal to the rank (scale 1; PEFT has no alpha tensor and a scale of 1). The
type is the one asked for or, by default, the stored type of the first module's weights in the
tuned checkpoint (`stored_types` lists every type the modules' weights have, so a mix can be
reported). No tensor data is read.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Final

from anima_merger.core.arch import LoraTarget, detect_anima
from anima_merger.core.io import DTYPE_SIZES, refuse_scaled_fp8
from anima_merger.core.io_write import PlannedTensor
from anima_merger.core.lora_extract_errors import (
    ExtractGenerationsDiffer,
    ExtractShapesDiffer,
    NothingToExtract,
    UnsupportedWeightType,
)
from anima_merger.core.lora_extract_factors import uses_exact_svd
from anima_merger.core.lora_extract_request import ExtractGroup, LoraExtractRequest
from anima_merger.core.lora_format.names import ModuleKeyNames, kohya_key_names, peft_key_names
from anima_merger.core.lora_rank_rules import RankRule
from anima_merger.core.messages import count_phrase, message
from anima_merger.core.precision import Precision
from anima_merger.core.safety_checkpoints import all_shapes, size_differences
from anima_merger.core.safety_types import LoadedCheckpoint

ALPHA_DTYPE: Final = "F32"  # the alpha tensors of a kohya output: tiny, and exact for any rank
_STORED: Final = {
    precision.dtype_name: precision
    for precision in (Precision.FP32, Precision.BF16, Precision.FP16)
}
_SHOWN_SIZES: Final = 4
_ATTN_MLP_COMPONENTS: Final = ("self_attn", "cross_attn", "mlp")
_ADALN_COMPONENT: Final = "adaln"
_LLM_ADAPTER_GROUP: Final = "llm_adapter"


@dataclass(frozen=True, eq=False)
class PreparedExtract:
    """The two recognized checkpoints: A (the base) and B (the tuned one)."""

    base: LoadedCheckpoint
    tuned: LoadedCheckpoint


@dataclass(frozen=True)
class ModuleMeasure:
    """What the first pass found out about one module.

    `identical` means the weight is the same in both checkpoints (no module is written); `rank`
    is the rank the rule gives; `kept` and `total` are the squared norm of what the rank keeps
    and of the whole difference, `base_energy` the squared norm of the weight in A.
    """

    module: str
    identical: bool
    rank: int
    kept: float
    total: float
    base_energy: float

    @property
    def share(self) -> float:
        """The part of the energy of the difference kept, 0 to 1."""
        return min(self.kept / self.total, 1.0) if self.total > 0.0 else 1.0


@dataclass(frozen=True)
class ModulePlan:
    """One module of the output: the two weights it is made from and its size."""

    target: LoraTarget
    base_key: str  # the key of the weight in the file of A
    tuned_key: str  # the key of the weight in the file of B
    out_features: int
    in_features: int
    cap: int  # the most rank the module may get
    rank: int


@dataclass(frozen=True, eq=False)
class ExtractPlan:
    """The recognized inputs and the modules of the output, in file order."""

    prepared: PreparedExtract
    modules: tuple[ModulePlan, ...]
    rule: RankRule
    precision: Precision
    file_format: str
    stored_types: tuple[str, ...]  # the types of B's weights when the precision is kept
    candidates: int  # the modules the groups chosen cover
    identical: int = 0  # of them, left out because the weight is the same in both

    @property
    def svd_method(self) -> str:
        """`exact` when every module is solved with the exact SVD, `randomized` when none is,
        else `mixed` (see `core.lora_extract_factors`)."""
        exact = {uses_exact_svd(m.cap, (m.out_features, m.in_features)) for m in self.modules}
        return "mixed" if len(exact) > 1 else ("exact" if exact == {True} else "randomized")

    @property
    def paths(self) -> tuple[Path, ...]:
        return (self.prepared.base.header.path, self.prepared.tuned.header.path)

    def key_names(self, module: ModulePlan) -> ModuleKeyNames:
        """The keys of an output module in the format of the file."""
        if self.file_format == "peft":
            return peft_key_names(module.target)
        return kohya_key_names(module.target)

    def with_measures(self, measures: Sequence[ModuleMeasure]) -> "ExtractPlan":
        """The plan without the identical modules and with the ranks measured, one measure per
        module in order. Raises NothingToExtract when no module is left."""
        kept: list[ModulePlan] = []
        for module, measure in zip(self.modules, measures, strict=True):
            if measure.module != module.target.module:
                raise ValueError(
                    f"the measure of {measure.module!r} was given for {module.target.module!r}"
                )
            if not measure.identical:
                kept.append(replace(module, rank=measure.rank))
        if not kept:
            raise NothingToExtract(
                f"the two checkpoints are identical in all the {len(self.modules)} modules "
                "chosen, so there is no difference to extract. Check that you did not give the "
                "same model twice, or choose more groups of modules (adaln, llm_adapter)"
            )
        return replace(self, modules=tuple(kept), identical=len(self.modules) - len(kept))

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
    def read_bytes(self) -> int:
        """The bytes of weights one pass over the modules reads, from both checkpoints."""
        base = self.prepared.base.header.tensors
        tuned = self.prepared.tuned.header.tensors
        return sum(base[m.base_key].nbytes + tuned[m.tuned_key].nbytes for m in self.modules)


def prepare_extract(request: LoraExtractRequest) -> PreparedExtract:
    """Recognize both checkpoints and check they fit each other.

    Raises ScaledFp8File, the errors of `detect_anima` (a LoRA is LoraNotCheckpoint),
    ExtractGenerationsDiffer and ExtractShapesDiffer; the messages say what to do.
    """
    for header in (request.base, request.tuned):
        refuse_scaled_fp8(header)
    base = LoadedCheckpoint(detect_anima(request.base), request.base)
    tuned = LoadedCheckpoint(detect_anima(request.tuned), request.tuned)
    _check_generation(base, tuned)
    _check_shapes(base, tuned)
    return PreparedExtract(base, tuned)


def _check_generation(base: LoadedCheckpoint, tuned: LoadedCheckpoint) -> None:
    if base.model.block_count == tuned.model.block_count:
        return
    raise ExtractGenerationsDiffer(
        message(
            tuned.header.path,
            f"this checkpoint has {tuned.model.block_count} blocks "
            f"({tuned.model.profile.generation.label}) and {base.header.path.name!r} has "
            f"{base.model.block_count} blocks ({base.model.profile.generation.label}): a LoRA "
            "holds the difference between weights of the same layers, and the blocks of two "
            "generations are not the same layers",
            "Use two checkpoints of the same generation. A checkpoint cannot be remapped to "
            "another generation (the remap works on LoRAs only)",
        )
    )


def _check_shapes(base: LoadedCheckpoint, tuned: LoadedCheckpoint) -> None:
    shapes_a, shapes_b = all_shapes(base), all_shapes(tuned)
    differing = [
        key for key, shape in shapes_a.items() if key in shapes_b and shapes_b[key] != shape
    ]
    if not differing:
        return
    examples = [f"{key}: {shapes_a[key]} against {shapes_b[key]}" for key in differing]
    sizes = size_differences(base, tuned, differing)
    why = f"; they differ in {', '.join(sizes[:_SHOWN_SIZES])}" if sizes else ""
    raise ExtractShapesDiffer(
        message(
            tuned.header.path,
            f"its tensors do not have the shapes of {base.header.path.name!r}: "
            + count_phrase("tensor differs", "tensors differ", examples)
            + why,
            "Use two checkpoints of the same model size: a difference between shapes that "
            "differ does not exist",
        )
    )


def group_of(target: LoraTarget) -> ExtractGroup | None:
    """The group of modules a LoRA target belongs to, None for the ones never extracted."""
    if target.block is not None and target.component in _ATTN_MLP_COMPONENTS:
        return ExtractGroup.ATTN_MLP
    if target.block is not None and target.component == _ADALN_COMPONENT:
        return ExtractGroup.ADALN
    if target.group == _LLM_ADAPTER_GROUP:
        return ExtractGroup.LLM_ADAPTER
    return None


def build_extract_plan(request: LoraExtractRequest, prepared: PreparedExtract) -> ExtractPlan:
    """The modules of the extraction. Raises UnsupportedWeightType when the type of the weights
    cannot be kept and no precision was chosen."""
    base = prepared.base
    modules = tuple(
        _module_plan(request.rule, prepared, target)
        for target in base.model.profile.lora_targets.values()
        if group_of(target) in request.include
    )
    if not modules:
        raise NothingToExtract(
            "no module of this model belongs to the groups chosen, so there is nothing to "
            "extract. Choose at least one group of modules (attn_mlp, adaln or llm_adapter)"
        )
    precision, types = _output_precision(request, prepared, modules)
    return ExtractPlan(
        prepared, modules, request.rule, precision, request.file_format, types, len(modules)
    )


def _module_plan(rule: RankRule, prepared: PreparedExtract, target: LoraTarget) -> ModulePlan:
    base_key = prepared.base.model.file_key(target.weight_key)
    tuned_key = prepared.tuned.model.file_key(target.weight_key)
    out_features, in_features = prepared.base.header.tensors[base_key].shape
    cap = min(rule.max_rank, out_features, in_features)
    return ModulePlan(target, base_key, tuned_key, out_features, in_features, cap, cap)


def _output_precision(
    request: LoraExtractRequest, prepared: PreparedExtract, modules: Sequence[ModulePlan]
) -> tuple[Precision, tuple[str, ...]]:
    """The precision asked for, else the widest of the types the weights of B are stored in
    among fp32, bf16 and fp16 (fp32 when bf16 and fp16 are mixed, else the single one)."""
    if request.precision is not None:
        return request.precision, ()
    tensors = prepared.tuned.header.tensors
    types = tuple(sorted({tensors[m.tuned_key].dtype for m in modules}))
    usable = [dtype for dtype in types if dtype in _STORED]
    if not usable:
        raise UnsupportedWeightType(
            message(
                prepared.tuned.header.path,
                f"the weights of the modules are stored as {', '.join(types)}, types a LoRA "
                "cannot be written back in",
                "Choose an output precision (fp32, bf16 or fp16)",
            )
        )
    wide = "F32" in usable or len(usable) > 1
    return (Precision.FP32 if wide else _STORED[usable[0]]), types
