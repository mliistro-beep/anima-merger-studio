"""Precision: encode float32 tensors as fp32, bf16, fp16 or fp8 and rewrite a file in one of them.

`encode_tensor` turns one float32 tensor into the little-endian bytes of a precision (torch rounds
to the nearest value, ties to even). A value that would become infinite in fp16 or bf16, or whose
magnitude is above 448 in fp8 (torch saturates there without a word), raises `PrecisionOverflow`
naming the tensor: the file would be silently wrong otherwise. A value that is rounded to zero is
not an error, it is counted, and the conversion reports the count as a warning.

`convert_precision` rewrites a checkpoint or a LoRA through `core.io_write.write_safetensors`, one
tensor at a time (memory stays at about one tensor), with the metadata of the source kept and the
tensors in the order of the source's data. A tensor that is already in the target dtype, and any
tensor that is not a float weight (integers, BOOL, F8_E8M0), is copied byte for byte with
`read_raw`. That read refuses NaN and infinity in a weight dtype (the reader's default), so a
damaged tensor is not copied either; integers and BOOL are not looked at. A full check of a file
(`core/safety.py`, step M1.5) is not done here. Tensors that are converted are read with the NaN
check of the reader too. An F64 tensor is narrowed to float32: a value too large for it is
`PrecisionOverflow`, and values that fall to zero are counted with the others. The alpha scalars
of a LoRA are converted like every other float tensor (a bf16 alpha keeps 8 bits of mantissa).

fp8 (F8_E4M3 only) is for checkpoints only: it is refused for a LoRA, whose values are small
(measured on a real LoRA, about 14% of the values became zero and the relative error was 6.5%;
on a real checkpoint 10% became zero and the error was 2.7%), and the effect of fp8 on images is
not verified. ComfyUI "fp8 scaled" files are refused by the reader (`ScaledFp8File`).
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect import FileKind, FileReport, classify_header
from anima_merger.core.io import SafetensorsHeader, TensorInfo, refuse_scaled_fp8, short_text
from anima_merger.core.io_tensor_data import WEIGHT_DTYPES, TensorReader, open_tensors
from anima_merger.core.io_write import PlannedTensor, write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.messages import message
from anima_merger.core.safety_types import Code, Finding, Reliability, messages, warning

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

# The largest finite float8_e4m3fn value; torch.to(float8_e4m3fn) saturates above it.
FP8_MAX = 448.0
_SIGN_FREE_MASKS = {1: 0x7F, 2: 0x7FFF}
_FP8_MEASURED = "measured on a real checkpoint: 10% of the values became zero, 2.7% relative error"


class Precision(Enum):
    """A precision a model can be saved in; the value is the name shown to the user."""

    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"

    @property
    def dtype_name(self) -> str:
        """The safetensors dtype name (fp8 is F8_E4M3)."""
        return _SPECS[self][0]

    @property
    def torch_dtype(self) -> torch.dtype:
        return _SPECS[self][1]


_SPECS = {
    Precision.FP32: ("F32", torch.float32),
    Precision.BF16: ("BF16", torch.bfloat16),
    Precision.FP16: ("F16", torch.float16),
    Precision.FP8: ("F8_E4M3", torch.float8_e4m3fn),
}
_ADVICE = {
    Precision.FP32: "Check that the file is the right one",
    Precision.BF16: "Save it as fp32",
    Precision.FP16: "Save it as bf16 (a far larger range, less precision) or fp32",
    Precision.FP8: "Save it as bf16, fp16 or fp32",
}


class PrecisionError(AnimaMergerError):
    """A conversion of precision cannot be done; the message says what to do."""


class PrecisionOverflow(PrecisionError):
    """A value does not fit the precision asked for, and would have been saved wrong."""


class Fp8NotAllowed(PrecisionError):
    """fp8 was asked for a LoRA: its values are too small for it."""


class UnsupportedSource(PrecisionError):
    """The file is not an Anima checkpoint or an Anima LoRA of a supported generation."""


@dataclass(frozen=True)
class EncodedTensor:
    """The bytes of a tensor in a precision, and how many of its values rounded to zero."""

    data: "ReadableBuffer"  # contiguous, little-endian, ready for the writer
    nonzero: int  # values that were not zero in the float32 tensor
    zeroed: int  # of those, values that are zero (or negative zero) after the conversion


@dataclass(frozen=True)
class PrecisionResult:
    """The file written, and what the user has to be told about the conversion."""

    path: Path
    findings: tuple[Finding, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


def encode_tensor(
    tensor: torch.Tensor, precision: Precision, *, path: Path, name: str
) -> EncodedTensor:
    """The bytes of `tensor` (any shape, row-major) in `precision`, or an error.

    `path` and `name` only say where a problem is. PrecisionError for a NaN or infinite input,
    PrecisionOverflow for a value that does not fit (see the module text).
    """
    flat = tensor.detach().to(torch.float32).reshape(-1)
    if flat.numel() == 0:
        return EncodedTensor(b"", 0, 0)
    if not bool(torch.isfinite(flat).all()):
        raise PrecisionError(
            message(
                path,
                f"tensor {short_text(name)} holds NaN or infinite values and cannot be converted",
                "The file is damaged: download or save it again",
            )
        )
    converted = _convert(flat, precision, path, name)
    nonzero = int((flat != 0).sum())
    zeroed = _count_zeroed(flat, converted, precision)
    return EncodedTensor(memoryview(converted.view(torch.uint8).numpy()), nonzero, zeroed)


def _convert(flat: torch.Tensor, precision: Precision, path: Path, name: str) -> torch.Tensor:
    """`flat` in the dtype of `precision`; PrecisionOverflow when a value does not fit."""
    if precision is Precision.FP8:
        largest = float(flat.abs().max())
        if largest > FP8_MAX:
            raise _overflow(path, name, precision, f"a value of magnitude {largest:.6g}", FP8_MAX)
    converted = flat.to(precision.torch_dtype)
    if precision in (Precision.FP16, Precision.BF16) and bool(torch.isinf(converted).any()):
        largest = float(flat.abs().max())
        limit = float(torch.finfo(precision.torch_dtype).max)
        raise _overflow(path, name, precision, f"a value of magnitude {largest:.6g}", limit)
    return converted


def _overflow(
    path: Path, name: str, precision: Precision, what: str, limit: float
) -> PrecisionOverflow:
    return PrecisionOverflow(
        message(
            path,
            f"tensor {short_text(name)} has {what}, which does not fit {precision.value} "
            f"(the largest value is {limit:.6g}); saving it would make the model wrong",
            _ADVICE[precision],
        )
    )


def _count_zeroed(flat: torch.Tensor, converted: torch.Tensor, precision: Precision) -> int:
    """How many non-zero values of `flat` are zero in `converted` (negative zero included)."""
    if precision is Precision.FP32:
        return 0
    bits = converted.view(torch.uint8 if precision is Precision.FP8 else torch.int16)
    magnitude = bits & _SIGN_FREE_MASKS[converted.element_size()]
    return int(((flat != 0) & (magnitude == 0)).sum())


def fp8_loss_warning(*, nonzero: int, zeroed: int) -> str:
    """The warning of an fp8 file: the share of non-zero values that became zero, measured."""
    share = 100 * zeroed / nonzero if nonzero else 0.0
    return (
        f"fp8 keeps only 3 bits of mantissa: {zeroed} of {nonzero} non-zero values ({share:.1f}%) "
        f"became zero in this file and the others were rounded ({_FP8_MEASURED}). The effect on "
        "images is not verified: compare images with the original before you rely on this file, "
        "and use bf16 or fp16 if in doubt"
    )


@dataclass
class LossTally:
    """Counts of the values met while converting; the only mutable object of this module.

    `converted` is the number of tensors that were encoded (not copied as they were).
    """

    nonzero: int = 0
    zeroed: int = 0
    converted: int = 0

    def add(self, encoded: EncodedTensor, lost_before: int = 0) -> None:
        """Count one encoded tensor; `lost_before` values were already lost to zero before it."""
        self.nonzero += encoded.nonzero + lost_before
        self.zeroed += encoded.zeroed + lost_before
        self.converted += 1


def kept_type_finding(
    count: int, types: Sequence[str], precision: Precision, reason: str, closing: str
) -> Finding:
    """The warning that `count` float tensors keep their stored `types` and not `precision`.

    `reason` says why (what those tensors are and who keeps them), `closing` is the last
    sentence; a merge and a bake share the rest of the words."""
    verb = "tensor keeps its" if count == 1 else "tensors keep their"
    return warning(
        Code.PRECISION_KEPT_TYPE,
        f"{count} {verb} stored type ({', '.join(types)}) and not {precision.value}: {reason}, "
        f"so the file is not entirely in {precision.value}. {closing}",
    )


# Hashes that sd-scripts writes in the metadata of a LoRA. `sshs_model_hash` (SHA-256 of the data
# after the header, library/model_io.py) and `modelspec.hash_sha256` (SHA-256 of the tensor data
# in order, library/sai_model_spec.py) are computed on the tensor DATA, not on the names or the
# header, so they stay true while the data bytes are the same. `sshs_legacy_hash` is the SHA-256
# of 64 KiB at offset 0x100000 of the whole file: it depends on the header length too, so it is
# also false after a rename. Checked in the sd-scripts of the anima trainer, not in other tools.
DATA_HASH_KEYS = ("sshs_model_hash", "modelspec.hash_sha256")
LEGACY_HASH_KEY = "sshs_legacy_hash"


def without_hashes(metadata: Mapping[str, str], keys: Iterable[str]) -> dict[str, str]:
    """A copy of `metadata` without `keys`."""
    dropped = frozenset(keys)
    return {key: value for key, value in metadata.items() if key not in dropped}


def convert_precision(
    header: SafetensorsHeader,
    dest: str | Path,
    precision: Precision,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> PrecisionResult:
    """Write the file of `header` to the new file `dest` in `precision`, and say what was lost.

    Refused before anything is written: a ComfyUI "fp8 scaled" file (ScaledFp8File, first),
    anything that is not an Anima checkpoint or an Anima LoRA of a supported generation
    (UnsupportedSource) and fp8 for a LoRA (Fp8NotAllowed). Float tensors are read as float32 and
    encoded (PrecisionOverflow, TensorReadError for NaN); the others are copied as they are, see
    the module text. The hashes that sd-scripts wrote in the metadata are removed when some data
    changes (`without_hashes`). `protected` and the source file itself can not be the
    destination. `progress` and `cancel` are those of `core.io_write.write_safetensors`, whose
    errors, and those of the reader (FileChanged, OSError), propagate; nothing is left behind on
    failure.
    """
    refuse_scaled_fp8(header)
    _check_scope(header, precision)
    infos = sorted(header.tensors.values(), key=lambda info: info.data_offsets)
    plan = [PlannedTensor(info.name, _target_dtype(info, precision), info.shape) for info in infos]
    changed = any(item.dtype != info.dtype for item, info in zip(plan, infos, strict=True))
    tally = LossTally()
    written = write_safetensors(
        dest,
        plan,
        _converted(header, infos, precision, tally),
        metadata=without_hashes(
            header.metadata, (*DATA_HASH_KEYS, LEGACY_HASH_KEY) if changed else ()
        ),
        protected=[*protected, header.path],
        progress=progress,
        cancel=cancel,
    )
    return PrecisionResult(written, precision_findings(precision, tally))


def _target_dtype(info: TensorInfo, precision: Precision) -> str:
    return precision.dtype_name if info.dtype in WEIGHT_DTYPES else info.dtype


def _converted(
    header: SafetensorsHeader, infos: list[TensorInfo], precision: Precision, tally: LossTally
) -> Iterator[tuple[str, "ReadableBuffer"]]:
    """The tensors in file order, converted or copied; opens the source for as long as it runs."""
    with open_tensors(header) as reader:
        for info in infos:
            if _target_dtype(info, precision) == info.dtype:
                yield info.name, reader.read_raw(info.name)
            else:
                yield info.name, encode_stored(reader, header.path, info, precision, tally)


def encode_stored(
    reader: TensorReader, path: Path, info: TensorInfo, precision: Precision, tally: LossTally
) -> "ReadableBuffer":
    """One stored tensor read from `reader` and encoded in `precision`; its locals are freed on
    return. An F64 tensor is narrowed to float32 and the values that vanish are counted in
    `tally`, as `convert_precision` does; the merge uses it for the tensors it keeps from A."""
    lost = 0
    if info.dtype == "F64" and info.nbytes > 0:
        values, lost = _narrow_f64(reader.read_raw(info.name), path, info.name, info.shape)
    else:
        values = reader.read(info.name)
    encoded = encode_tensor(values, precision, path=path, name=info.name)
    tally.add(encoded, lost)
    return encoded.data


def _narrow_f64(
    raw: bytes, path: Path, name: str, shape: tuple[int, ...]
) -> tuple[torch.Tensor, int]:
    """An F64 tensor as float32, and how many non-zero values became zero on the way.

    The bytes were checked for NaN and infinity in F64 by the reader. A value that is finite in
    F64 and infinite in float32 is PrecisionOverflow: the math of this app is float32.
    """
    wide = torch.frombuffer(bytearray(raw), dtype=torch.float64).reshape(shape)
    narrow = wide.to(torch.float32)
    if bool(torch.isinf(narrow).any()):
        raise PrecisionOverflow(
            message(
                path,
                f"tensor {short_text(name)} holds a value too large for this app, which does "
                "its math in float32 (largest value 3.4e38)",
                "Save the model again in fp32, bf16 or fp16 with the tool that made it",
            )
        )
    return narrow, int(((wide != 0) & (narrow == 0)).sum())


def precision_findings(precision: Precision, tally: LossTally) -> tuple[Finding, ...]:
    """What the user is told about the values the conversion to `precision` lost."""
    if precision is Precision.FP8 and tally.converted == 0:
        return (
            warning(
                Code.PRECISION_ALREADY_FP8,
                "This file already stores its weights in fp8: nothing was converted by this step",
            ),
        )
    if precision is Precision.FP8:
        return (
            warning(
                Code.PRECISION_FP8_LOSS,
                fp8_loss_warning(nonzero=tally.nonzero, zeroed=tally.zeroed),
                Reliability.TO_VERIFY,
            ),
        )
    if tally.zeroed:
        return (
            warning(
                Code.PRECISION_ZEROED,
                f"{tally.zeroed} of {tally.nonzero} non-zero values were too small for "
                f"{precision.value} (or for float32, in an F64 source) and were rounded to zero",
            ),
        )
    return ()


def precision_warnings(precision: Precision, tally: LossTally) -> tuple[str, ...]:
    """The messages of `precision_findings`, for the conflict fix report: it gives them its own
    code (`FIX_PRECISION_LOSS`), which its JSON report already writes."""
    return messages(precision_findings(precision, tally))


_SCOPE = (
    "Converting the precision works only on an Anima checkpoint or an Anima LoRA of a "
    "supported generation"
)


def _check_scope(header: SafetensorsHeader, precision: Precision) -> None:
    """Refuse a file that is not an Anima checkpoint or LoRA; fp8 only for the checkpoint."""
    report = classify_header(header)
    if report.kind is FileKind.CHECKPOINT:
        return
    if report.kind is not FileKind.LORA:
        raise UnsupportedSource(_unsupported_text(report))
    if precision is Precision.FP8:
        raise Fp8NotAllowed(
            message(
                header.path,
                "fp8 is refused for a LoRA: LoRA values are small, and fp8 cannot keep them "
                "(measured on a real LoRA, about 14% of the values became zero and the relative "
                "error was 6.5%; the effect on images is not verified)",
                "Save the LoRA as fp16 or bf16 instead",
            )
        )


def _unsupported_text(report: FileReport) -> str:
    """What the file is (the inspector's words) and what the conversion accepts."""
    if report.kind is FileKind.TEXT_ENCODER:
        return message(
            report.path,
            "this is the text encoder of Anima (Qwen3), not a checkpoint or a LoRA",
            _SCOPE,
        )
    return f"{(report.message or '').rstrip('.')}. {_SCOPE}"
