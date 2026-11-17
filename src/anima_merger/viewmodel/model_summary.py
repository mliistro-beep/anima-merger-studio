"""What the model picker says about a file, worked out from its header (no tensors are read).

`check_model_path` decides whether a path may be looked at (a `.safetensors` file); `summarize`
turns the `FileReport` of `core.inspect` into one line under the field, in plain words, with what
to do when the file cannot be used.
"""

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from anima_merger.core.arch import GENERATIONS
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.inspect import CheckpointDetail, FileKind, FileReport, LoraDetail
from anima_merger.core.io import short_text

Expect = Literal["checkpoint", "lora", "any"]
SUFFIX: Final = ".safetensors"
_PICKLE_SUFFIXES: Final = frozenset({".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle"})


class ModelPathError(AnimaMergerError):
    """The path cannot be a model file; the message says what to choose instead."""


def check_model_path(text: str) -> Path:
    """The path of a `.safetensors` file that exists, else a `ModelPathError`."""
    stripped = text.strip()
    if not stripped:
        raise ModelPathError("The path is empty. Choose a .safetensors file with Browse.")
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in stripped):
        raise ModelPathError(
            "The path has an invisible or control character. Choose the file with Browse "
            "instead of pasting its name."
        )
    path = Path(stripped)
    suffix = path.suffix.lower()
    if suffix in _PICKLE_SUFFIXES:
        raise ModelPathError(
            f"{short_text(path.name)} is a {suffix} file. This app opens only .safetensors "
            "files, because a .ckpt, .pt or .bin file can run code when it is opened. Convert "
            "it to .safetensors with a trusted tool, or download the .safetensors version."
        )
    if suffix != SUFFIX:
        raise ModelPathError(
            f"{short_text(path.name)} is not a .safetensors file. Choose a file whose name "
            "ends in .safetensors."
        )
    if not path.exists():
        raise ModelPathError(
            f"The file {short_text(str(path))} does not exist. Check the path or choose the "
            "file again with Browse."
        )
    if not path.is_file():
        raise ModelPathError(f"{short_text(path.name)} is not a file. Choose a model file.")
    return path


@dataclass(frozen=True)
class ModelSummary:
    """The line shown under the field. `block_count` is set only for a usable file; for a LoRA it
    is the smallest generation that holds its blocks (`block_count_exact` False)."""

    ok: bool
    text: str
    block_count: int | None = None
    block_count_exact: bool = False


_PROBLEMS: Final[dict[FileKind, str]] = {
    FileKind.UNREADABLE: (
        "This file cannot be read as a safetensors file. The download may be unfinished or the "
        "file damaged: download it again."
    ),
    FileKind.NOT_ANIMA: "This file is not an Anima model or LoRA. Choose a file made for Anima.",
    FileKind.TEXT_ENCODER: (
        "This is the text encoder of Anima, not a model to work on. Choose a checkpoint or a LoRA."
    ),
    FileKind.UNSUPPORTED_GENERATION: (
        "This file is Anima, but of a generation this version cannot use yet."
    ),
    FileKind.LORA_REJECTED: (
        "This LoRA is of a kind this app cannot use. Choose a standard LoRA (kohya or PEFT)."
    ),
    FileKind.CHECKPOINT_REJECTED: (
        "This checkpoint is damaged or incomplete. Download it again or choose another file."
    ),
}


# The float types of the weights of a model. A test keeps this equal to
# `core.io_tensor_data.WEIGHT_DTYPES`, which needs torch and so is not imported here.
FLOAT_DTYPES: Final = frozenset({"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"})


@dataclass(frozen=True)
class FileFacts:
    """What a page may decide on from the header of a usable file (hashable, so it can be part
    of the snapshot of a form check). `block_count` is exact for a checkpoint and, for a LoRA,
    the smallest generation that holds its blocks (None: no block modules). `prefix` is the key
    prefix of a checkpoint; `float_dtypes` the float types a checkpoint stores (a LoRA report has
    none); `lora_format`, `has_text_encoder` and `remap_stamp_to` (the generation the stamp of an
    earlier remap says the LoRA was moved to) are about a LoRA."""

    is_lora: bool
    block_count: int | None
    prefix: str | None = None
    float_dtypes: tuple[str, ...] = ()
    lora_format: str | None = None
    has_text_encoder: bool = False
    remap_stamp_to: int | None = None


def file_facts(report: FileReport) -> FileFacts | None:
    """The facts of a usable checkpoint or LoRA, or None for any other file (the same files
    `summarize` calls usable)."""
    checkpoint, lora = report.checkpoint, report.lora
    if report.kind is FileKind.CHECKPOINT and checkpoint and checkpoint.block_count is not None:
        dtypes = tuple(name for name in checkpoint.dtypes if name in FLOAT_DTYPES)
        return FileFacts(False, checkpoint.block_count, checkpoint.prefix, dtypes)
    if report.kind is FileKind.LORA and lora is not None:
        return FileFacts(
            True,
            lora.min_blocks,
            lora_format=lora.file_format,
            has_text_encoder=lora.text_encoder_modules > 0,
            remap_stamp_to=lora.remap_stamp_to,
        )
    return None


_UNUSABLE: Final = "This file cannot be used here. Choose a checkpoint or a LoRA made for Anima."


def _wrong_kind(found: str, wanted: str) -> ModelSummary:
    return ModelSummary(
        False,
        f"This file is a {found}, but this field needs a {wanted}. Choose a {wanted} file.",
    )


def _checkpoint(detail: CheckpointDetail, block_count: int) -> ModelSummary:
    spec = GENERATIONS.get(block_count)
    name = spec.label if spec is not None else str(detail.generation)
    parts = ["Checkpoint", name, f"{block_count} blocks", "/".join(detail.dtypes)]
    if detail.variant is not None:
        parts.append(detail.variant)
    return ModelSummary(True, ", ".join(parts), block_count, True)


def _lora(detail: LoraDetail) -> ModelSummary:
    ranks = (
        str(detail.rank_min)
        if detail.rank_min == detail.rank_max
        else f"{detail.rank_min}-{detail.rank_max}"
    )
    parts = ["LoRA", f"format {detail.file_format}", f"rank {ranks}"]
    if detail.min_blocks is not None:
        parts.append(
            f"at least {detail.min_blocks} blocks (a LoRA file does not say which generation "
            "it was trained for)"
        )
    if detail.remap_stamp_to is not None:
        parts.append(f"already remapped to {detail.remap_stamp_to} blocks by this app")
    return ModelSummary(True, ", ".join(parts), detail.min_blocks, False)


def summarize(report: FileReport, expect: Expect) -> ModelSummary:
    """The summary of a report for a field that expects a checkpoint, a LoRA or either."""
    checkpoint, lora = report.checkpoint, report.lora
    if report.kind is FileKind.CHECKPOINT and checkpoint and checkpoint.block_count is not None:
        if expect == "lora":
            return _wrong_kind("checkpoint", "LoRA")
        return _checkpoint(checkpoint, checkpoint.block_count)
    if report.kind is FileKind.LORA and lora is not None:
        return _wrong_kind("LoRA", "checkpoint") if expect == "checkpoint" else _lora(lora)
    problem = _PROBLEMS.get(report.kind, _UNUSABLE)
    more = f" Details: {short_text(report.message)}" if report.message else ""
    return ModelSummary(False, problem + more)
