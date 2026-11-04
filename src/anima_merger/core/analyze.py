"""Analysis of one checkpoint: what the header says, and (optionally) what the weights hold."""

import math
from collections import Counter
from pathlib import Path

from anima_merger.core.analyze_meta import split_metadata
from anima_merger.core.analyze_structure import key_diff
from anima_merger.core.analyze_types import (
    CheckpointAnalysis,
    DtypeCount,
    GroupCount,
    NameList,
    Rejection,
)
from anima_merger.core.arch import (
    AnimaModel,
    ArchitectureError,
    LoraNotCheckpoint,
    NotAnimaModel,
    detect_anima,
)
from anima_merger.core.io import SafetensorsHeader, refuse_scaled_fp8
from anima_merger.core.jobs import CancelFn, ProgressFn

BLOCKS_GROUP = "blocks"


def _dtype_counts(header: SafetensorsHeader) -> tuple[DtypeCount, ...]:
    tensors: Counter[str] = Counter()
    parameters: Counter[str] = Counter()
    for info in header.tensors.values():
        tensors[info.dtype] += 1
        parameters[info.dtype] += math.prod(info.shape)
    return tuple(DtypeCount(d, tensors[d], parameters[d]) for d in sorted(tensors))


def _group_counts(header: SafetensorsHeader, model: AnimaModel) -> tuple[GroupCount, ...]:
    tensors: Counter[str] = Counter()
    parameters: Counter[str] = Counter()
    for key, info in model.keys.items():
        group = BLOCKS_GROUP if info.block is not None else info.group
        tensors[group] += 1
        parameters[group] += math.prod(header.tensors[key].shape)
    return tuple(GroupCount(g, tensors[g], parameters[g]) for g in tensors)


def _without_path(text: str, path: Path) -> str:
    """The text of an error without the folder: the quoted path at its start is dropped and any
    other mention of the path becomes the file name, so a report never holds a folder name."""
    return text.replace(f"{str(path)!r}: ", "").replace(str(path), path.name)


def _rejected(header: SafetensorsHeader, exc: ArchitectureError) -> CheckpointAnalysis:
    """The facts of the header and the key differences of a file the layout check refused."""
    diff = key_diff(header)
    dtypes = _dtype_counts(header)
    return CheckpointAnalysis(
        file_name=header.path.name,
        size_bytes=header.file_size,
        tensor_count=len(header.tensors),
        parameter_count=sum(item.parameters for item in dtypes),
        dtypes=dtypes,
        generation=diff.generation,
        block_count=diff.block_count,
        variant=diff.variant,
        prefix=diff.prefix,
        groups=(),
        missing_keys=diff.missing,
        extra_keys=diff.extra,
        metadata=split_metadata(header),
        rejection=Rejection(type(exc).__name__, _without_path(str(exc), header.path)),
        scan=None,
    )


def analyze_checkpoint(
    header: SafetensorsHeader,
    *,
    read_weights: bool = True,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> CheckpointAnalysis:
    refuse_scaled_fp8(header)
    try:
        model = detect_anima(header)
    except (LoraNotCheckpoint, NotAnimaModel):
        raise
    except ArchitectureError as exc:
        return _rejected(header, exc)
    dtypes = _dtype_counts(header)
    scan = None
    if read_weights:
        # imported here: reading weights needs torch, and a header-only run must not load it
        from anima_merger.core.analyze_scan import scan_weights

        scan = scan_weights(header, model, progress=progress, cancel=cancel)
    return CheckpointAnalysis(
        file_name=header.path.name,
        size_bytes=header.file_size,
        tensor_count=len(header.tensors),
        parameter_count=sum(item.parameters for item in dtypes),
        dtypes=dtypes,
        generation=model.generation,
        block_count=model.block_count,
        variant=None if model.variant is None else model.variant.name,
        prefix=model.prefix,
        groups=_group_counts(header, model),
        missing_keys=NameList(),
        extra_keys=NameList(),
        metadata=split_metadata(header),
        rejection=None,
        scan=scan,
    )
