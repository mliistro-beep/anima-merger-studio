"""Read whole tensors, one at a time, as float32 from a safetensors file.

`io_tensor.read_scalars` is for single numbers; this module is for the weights themselves (LoRA
down/up matrices, checkpoint tensors). The header must have been read by `read_header`, which has
already checked that the offsets are inside the file. The file is opened once per `with` block as
a regular file only, read with seeks and never mapped, and before the first read its size and its
length prefix are compared with the header (a file replaced in between raises FileChanged).
Known limit: a file replaced by another of the same size whose header has the same length is not
detected (the header is not read again). The reads stay inside the old offsets, so the result is
only wrong values (NaN and infinities are still refused), never a read outside the tensor; whoever
can rewrite the user's model files already controls the model anyway.

Besides the weights, `read_raw` gives the stored bytes of a tensor as they are, for tensors that
do not change (integers, a tensor already in the target dtype); it checks NaN and infinity in
weight dtypes like `read` does, unless told not to. fp8 weights (F8_E4M3, F8_E5M2) are
read as float32 like the others. ComfyUI "fp8 scaled" files store weights that only mean something
when multiplied by a scale tensor stored next to them: `open_tensors` refuses them (ScaledFp8File),
so no operation can read their weights and silently get wrong values.

Memory: a read holds the raw bytes of the tensor and the float32 result at the same time, then
frees the raw bytes; the whole file is never in memory. safetensors stores little-endian values;
torch reads native byte order, so this module supports little-endian machines only (x86, ARM).
"""

import struct
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BufferedReader
from pathlib import Path

import torch

from anima_merger.core.io import (
    SafetensorsHeader,
    SafetensorsHeaderError,
    TensorInfo,
    open_regular,
    refuse_scaled_fp8,
    short_text,
)
from anima_merger.core.io_tensor import FileChanged

# The largest tensor of a real Anima checkpoint is the llm_adapter embedding (32128 x 1024, 132 MB
# in float32); the biggest MLP weight is 8192 x 2048 (67 MB in float32); LoRA tensors are tiny.
# 256 MiB is about twice the largest of them. A read holds the raw bytes, the float32 result and
# the bool mask of the finite check at the same time: at the limit that is 896 MiB for F16/BF16
# (256 + 512 + 128), 576 MiB for F32 and 416 MiB for F64: that bounds ONE read, not the work done
# with the result. The block map holds the down and up matrices of a module together and works on
# float64 copies of both plus two rank x rank Gram matrices, so a damaged header that declares two
# tensors of the limit and a rank of MAX_LORA_RANK (4096, see core/lora_format/shapes.py) can still
# need about 3.5 GiB (2 x 512 MiB in float32, 2 x 1 GiB in float64, 3 x 128 MiB of Gram matrices
# and their product). Without the rank limit the Gram matrices alone could ask for far more.
# Callers that need more (a text encoder embedding in F32) pass `max_tensor_bytes`.
DEFAULT_MAX_TENSOR_BYTES = 256 * 1024 * 1024

_LENGTH_BYTES = 8
_TORCH_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
# The dtypes `read` converts to float32; the others can only be read raw.
WEIGHT_DTYPES = frozenset(_TORCH_DTYPES)


class TensorReadError(SafetensorsHeaderError):
    """A requested tensor cannot be read; `problem` says why (it does not hold the file name)."""

    own_advice = True

    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(f"{str(path)!r}: {problem}")
        self.problem = problem


class TensorNotFinite(TensorReadError):
    """A tensor holds NaN or infinite values: the file is damaged. The one read error an operation
    may treat as a problem of one module; every other TensorReadError (no memory, a size over the
    limit, a wrong dtype, a closed file) is about the read, not about the values."""


class TensorValueTooLarge(TensorReadError):
    """An F64 value is finite but does not fit float32, the math of this app."""


def _holds_non_finite(stored: torch.Tensor) -> bool:
    """True when `stored` (in the dtype of the file) has a NaN or an infinity."""
    return not bool(torch.isfinite(stored).all())


def _view(raw: bytes | bytearray, dtype: torch.dtype) -> torch.Tensor:
    """The bytes as a tensor, without a copy. Nothing writes to it, so the read-only warning
    torch gives for `bytes` does not apply."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(raw, dtype=dtype)


@dataclass
class TensorReader:
    """Reads tensors of one open file; create it with `open_tensors`, never directly."""

    header: SafetensorsHeader
    max_tensor_bytes: int
    _handle: BufferedReader = field(repr=False)
    _closed: bool = field(default=False, repr=False)

    def read(self, key: str, *, require_finite: bool = True) -> torch.Tensor:
        """The tensor as a new float32 CPU tensor of the stored shape.

        The result is contiguous and owns its memory: it never aliases the file or any buffer
        of the reader, and each call returns a new tensor. NaN or infinite values (after the
        conversion to float32) raise TensorReadError unless `require_finite` is False. The check is
        made on the stored dtype, so a real NaN or infinity in an F64 tensor is "damaged"; an F64
        value that is finite but does not fit float32 raises TensorValueTooLarge instead. A file
        that ends early raises FileChanged.
        """
        path = self.header.path
        if self._closed:
            raise TensorReadError(
                path, "the file was already closed. Read tensors inside the 'with' block"
            )
        info = self._info(key, weights=True)
        if info.nbytes == 0:
            return torch.empty(info.shape, dtype=torch.float32)
        try:
            result, problem = self._load(info, require_finite)
        except (MemoryError, RuntimeError) as error:
            # torch reports a failed CPU allocation as RuntimeError. A process under a hard
            # memory cap (cgroup) is killed instead and never gets here.
            raise self._no_memory(key, info) from error
        if problem == "too_large":
            raise TensorValueTooLarge(
                path,
                f"tensor {short_text(key)} holds a value too large for this app, which does its "
                "math in float32 (largest value 3.4e38). Save the model again in fp32, bf16 or "
                "fp16 with the tool that made it",
            )
        if problem == "not_finite":
            raise self._not_finite(key)
        return result

    def read_raw(self, key: str, *, require_finite: bool = True) -> bytes:
        """The stored bytes of the tensor, little-endian as in the file, with no conversion.

        For tensors that do not change (integers, or a weight already in the dtype it is saved
        as). Any dtype is allowed. The checks are those of `read`: closed file, missing tensor,
        size limit, FileChanged for a file that ends early, and, for a weight dtype (F64, F32,
        F16, BF16, F8_E4M3, F8_E5M2), NaN or infinite values, which raise the same TensorReadError
        unless `require_finite` is False. Tensors of any other dtype (integers, BOOL, F8_E8M0)
        are never looked at.
        """
        if self._closed:
            raise TensorReadError(
                self.header.path,
                "the file was already closed. Read tensors inside the 'with' block",
            )
        info = self._info(key, weights=False)
        if info.nbytes == 0:
            return b""
        self._handle.seek(_LENGTH_BYTES + self.header.header_size + info.data_offsets[0])
        try:
            raw = self._handle.read(info.nbytes)
        except MemoryError as error:
            raise self._no_memory(key, info) from error
        if len(raw) != info.nbytes:
            raise FileChanged(self.header.path)
        if require_finite and info.dtype in _TORCH_DTYPES:
            try:
                non_finite = _holds_non_finite(_view(raw, _TORCH_DTYPES[info.dtype]))
            except (MemoryError, RuntimeError) as error:
                raise self._no_memory(key, info) from error
            if non_finite:
                raise self._not_finite(key)
        return raw

    def _not_finite(self, key: str) -> TensorNotFinite:
        return TensorNotFinite(
            self.header.path,
            f"tensor {short_text(key)} holds NaN or infinite values. The file is damaged: "
            "download or save it again",
        )

    def _no_memory(self, key: str, info: TensorInfo) -> TensorReadError:
        return TensorReadError(
            self.header.path,
            f"there is not enough memory to read tensor {short_text(key)} "
            f"({info.nbytes} bytes). Close other programs and try again",
        )

    def _load(self, info: TensorInfo, require_finite: bool) -> tuple[torch.Tensor, str | None]:
        """The tensor as float32 and the problem with its values: None, "not_finite" (a NaN or
        infinity in the stored dtype) or "too_large" (finite in F64, infinite in float32)."""
        raw = bytearray(info.nbytes)
        self._handle.seek(_LENGTH_BYTES + self.header.header_size + info.data_offsets[0])
        if self._handle.readinto(raw) != info.nbytes:
            raise FileChanged(self.header.path)
        stored = _view(raw, _TORCH_DTYPES[info.dtype]).reshape(info.shape)
        if require_finite and _holds_non_finite(stored):
            return stored, "not_finite"
        result = stored.to(torch.float32, copy=True)
        if require_finite and info.dtype == "F64" and _holds_non_finite(result):
            return result, "too_large"
        return result, None

    def _info(self, key: str, *, weights: bool) -> TensorInfo:
        path = self.header.path
        label = f"tensor {short_text(key)}"
        info = self.header.tensors.get(key)
        if info is None:
            raise TensorReadError(
                path, f"there is no {label}. The file is not what it was expected to be"
            )
        if weights and info.dtype not in _TORCH_DTYPES:
            raise TensorReadError(
                path,
                f"{label} has dtype {info.dtype}, which is not a weight dtype this app reads "
                "(F32, F16, BF16, F64, F8_E4M3 or F8_E5M2)",
            )
        if info.nbytes > self.max_tensor_bytes:
            raise TensorReadError(
                path,
                f"{label} takes {info.nbytes} bytes, more than the limit of "
                f"{self.max_tensor_bytes} bytes. The file is probably not what it was "
                "expected to be",
            )
        return info


@contextmanager
def open_tensors(
    header: SafetensorsHeader, *, max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES
) -> Iterator[TensorReader]:
    """Open the file of `header` once and give a reader; the file is closed on exit.

    Raises ScaledFp8File for a ComfyUI "fp8 scaled" file (the one place that refuses it, so no
    operation can read such weights), FileChanged if the size or the length prefix differ from
    the header, and ValueError if `max_tensor_bytes` is not positive.
    OSError from opening the file propagates unchanged.
    """
    if max_tensor_bytes <= 0:
        raise ValueError("max_tensor_bytes must be positive")
    if sys.byteorder != "little":  # pragma: no cover - safetensors is little-endian only
        raise TensorReadError(header.path, "this app reads model files on little-endian CPUs only")
    refuse_scaled_fp8(header)  # before the file is opened: nothing to close
    handle, size = open_regular(header.path)
    reader = TensorReader(header, max_tensor_bytes, handle)
    try:
        with handle:
            prefix = handle.read(_LENGTH_BYTES)
            if size != header.file_size or prefix != struct.pack("<Q", header.header_size):
                raise FileChanged(header.path)
            yield reader
    finally:
        reader._closed = True
