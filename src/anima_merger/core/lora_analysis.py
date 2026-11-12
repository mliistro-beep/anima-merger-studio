"""Analysis of one LoRA: what the header says and (optionally) what the weights hold.

`analyze_lora(header)` reads the header and the alpha scalars (never the weights) and, unless
`read_weights=False`, every module once for the measures of `core.lora_analysis_weights`. Only
that last step needs torch: a header-only run does not load it. See `core.lora_analysis_types`
for the layers of the result.

Problems found in a readable LoRA are results (findings, a recipe that cannot be read, a
declared rank that differs, a module whose tensor holds NaN). The function raises only for a
file that cannot be analyzed at all: `LoraNotAnalyzable` (a checkpoint, a LoRA of another model,
a damaged or too new one; the message is the one of the LoRA reader, with what to do),
`InvalidSourceGeneration` (a `source_blocks` that is wrong), and the errors of reading the file
(`FileChanged`, `OSError`, `TensorReadError` for a tensor that cannot be read from the disk).

A LoRA variant (LoHa, LoKr, DoRA, OFT, LoCon, full differences) gets the header facts only: its
tensors are not a plain low-rank pair, so the weight measures do not apply to it. `source_blocks`
is ignored for a variant (it has no modules to place), and so are `read_weights`, `progress` and
`cancel`.

A module of a very high rank (up to 4096) takes seconds to measure and cannot be interrupted
inside: `cancel` is asked between modules only.
"""

from dataclasses import dataclass
from typing import Literal

from anima_merger.core.analyze import dtype_counts
from anima_merger.core.analyze_meta import split_metadata
from anima_merger.core.analyze_types import DtypeCount, MetadataSplit, shown_name
from anima_merger.core.arch import (
    GENERATIONS,
    PEFT_DIT_PREFIX,
    ArchitectureError,
    LoraNotCheckpoint,
    NotAnimaModel,
    build_profile,
    detect_anima,
)
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_analysis_errors import CheckpointNotLora, LoraNotAnalyzable
from anima_merger.core.lora_analysis_header import (
    declared_network,
    generation_choice,
    group_summaries,
    module_rows,
    network_findings,
    rank_distribution,
)
from anima_merger.core.lora_analysis_types import LoraAnalysis
from anima_merger.core.lora_findings import unverified_findings
from anima_merger.core.lora_format import (
    KOHYA_DIT_START,
    KOHYA_TE_START,
    IdentifiedLora,
    UnsupportedLoraType,
    count_anima_modules,
    identify_lora,
)
from anima_merger.core.lora_format.keys import variant_names
from anima_merger.core.lora_tags import TagsInfo, read_tags
from anima_merger.core.lora_training_info import TrainingInfo, read_training_info
from anima_merger.core.messages import message
from anima_merger.core.safety_turbo import lora_turbo_findings, lora_turbo_sign, turbo_sign_of

_KOHYA_STARTS = (KOHYA_DIT_START, KOHYA_TE_START)
_VARIANT_NOTE = (
    "The weight measures (norm, energy, effective rank, block map) apply to plain LoRAs only. "
    "This file is of type {kinds}, so only what its keys and its metadata say is shown"
)


def analyze_lora(
    header: SafetensorsHeader,
    *,
    source_blocks: int | None = None,
    read_weights: bool = True,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraAnalysis:
    """The analysis of the LoRA of `header` (see the module text).

    `source_blocks` is the generation the LoRA was made for, when the caller knows it (it wins
    over the remap stamp of the file and over the guess). `progress(done, total)` and `cancel()`
    work as in the other operations during the weights part (`Cancelled` is raised).
    """
    verdict = identify_lora(header)
    if isinstance(verdict, IdentifiedLora):
        return _plain(header, verdict, source_blocks, read_weights, progress, cancel)
    error = verdict.error
    if isinstance(error, UnsupportedLoraType):
        # identify_lora counts Anima modules with the base generation only, so a variant of a
        # larger generation comes back as "not Anima": count again with the largest one
        modules = _count_modules(header)
        if modules > 0:
            return _variant(header, modules)
    if isinstance(error, FileChanged | OSError):
        raise error
    if _is_checkpoint(header):
        raise CheckpointNotLora(
            message(
                header.path,
                "this is an Anima checkpoint, not a LoRA",
                "Analyze it as a checkpoint (analyze_checkpoint, or the analyze command)",
            )
        ) from error
    raise LoraNotAnalyzable(str(error)) from error


def _is_checkpoint(header: SafetensorsHeader) -> bool:
    """True for a file that looks like an Anima checkpoint (even one with a structure problem,
    which the checkpoint analysis reports)."""
    try:
        detect_anima(header)
    except (LoraNotCheckpoint, NotAnimaModel):
        return False
    except ArchitectureError:
        return True
    return True


@dataclass(frozen=True)
class _Facts:
    """What every analysis has, whatever the file turned out to be."""

    file_name: str
    size_bytes: int
    tensor_count: int
    parameter_count: int
    dtypes: tuple[DtypeCount, ...]
    metadata: MetadataSplit
    training: TrainingInfo
    tags: TagsInfo


def _facts(header: SafetensorsHeader) -> _Facts:
    dtypes = dtype_counts(header)
    return _Facts(
        file_name=shown_name(header.path.name),
        size_bytes=header.file_size,
        tensor_count=len(header.tensors),
        parameter_count=sum(item.parameters for item in dtypes),
        dtypes=dtypes,
        metadata=split_metadata(header),
        training=read_training_info(header.metadata),
        tags=read_tags(header.metadata, header.path.name),
    )


def _plain(
    header: SafetensorsHeader,
    verdict: IdentifiedLora,
    source_blocks: int | None,
    read_weights: bool,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> LoraAnalysis:
    parsed = verdict.parsed
    generation = generation_choice(header.path, verdict, source_blocks)
    rows = module_rows(parsed)
    network = declared_network(parsed, rows)
    weights = None
    if read_weights:
        # imported here: measuring the weights needs torch, and a header-only run must not load it
        from anima_merger.core.lora_analysis_weights import measure_weights

        rows, weights = measure_weights(
            header, parsed, rows, generation.blocks, progress=progress, cancel=cancel
        )
    findings = (
        *network_findings(verdict, rows, network),
        *lora_turbo_findings(verdict),
        *unverified_findings(header.path, parsed),
    )
    facts = _facts(header)
    return LoraAnalysis(
        file_name=facts.file_name,
        size_bytes=facts.size_bytes,
        tensor_count=facts.tensor_count,
        parameter_count=facts.parameter_count,
        dtypes=facts.dtypes,
        metadata=facts.metadata,
        training=facts.training,
        tags=facts.tags,
        file_format=parsed.file_format,
        variants=(),
        anima_modules=len(rows),
        generation=generation,
        modules=rows,
        groups=group_summaries(rows),
        ranks=rank_distribution(rows),
        network=network,
        turbo=lora_turbo_sign(verdict),
        findings=findings,
        weights=weights,
        weights_note=None,
    )


def _key_format(header: SafetensorsHeader) -> Literal["kohya", "peft"] | None:
    if any(key.startswith(PEFT_DIT_PREFIX) for key in header.tensors):
        return "peft"
    return "kohya" if any(key.startswith(_KOHYA_STARTS) for key in header.tensors) else None


def _count_modules(header: SafetensorsHeader) -> int:
    largest = max((g for g in GENERATIONS.values() if g.supported), key=lambda g: g.blocks)
    return count_anima_modules(header, build_profile(largest))


def _variant(header: SafetensorsHeader, modules: int) -> LoraAnalysis:
    kinds = tuple(variant_names(header.tensors))
    facts = _facts(header)
    return LoraAnalysis(
        file_name=facts.file_name,
        size_bytes=facts.size_bytes,
        tensor_count=facts.tensor_count,
        parameter_count=facts.parameter_count,
        dtypes=facts.dtypes,
        metadata=facts.metadata,
        training=facts.training,
        tags=facts.tags,
        file_format=_key_format(header),
        variants=kinds,
        anima_modules=modules,
        generation=None,
        modules=(),
        groups=(),
        ranks=None,
        network=None,
        turbo=turbo_sign_of(header.path.name, header.metadata),
        findings=(),
        weights=None,
        weights_note=_VARIANT_NOTE.format(kinds=", ".join(kinds)),
    )
