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

Memory: a read holds the raw bytes of the tensor and the float32 result at the same time, then
frees the raw bytes; the whole file is never in memory. safetensors stores little-endian values;
torch reads native byte order, so this module supports little-endian machines only (x86, ARM).
"""

import struct
import sys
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
}


class TensorReadError(SafetensorsHeaderError):
    """A requested tensor cannot be read; `problem` says why (it does not hold the file name)."""

    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(f"{str(path)!r}: {problem}")
        self.problem = problem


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
        conversion to float32) raise TensorReadError unless `require_finite` is False. A file
        that ends early raises FileChanged.
        """
        path = self.header.path
        if self._closed:
            raise TensorReadError(
                path, "the file was already closed. Read tensors inside the 'with' block"
            )
        info = self._info(key)
        if info.nbytes == 0:
            return torch.empty(info.shape, dtype=torch.float32)
        try:
            result, finite = self._load(info, require_finite)
        except (MemoryError, RuntimeError) as error:
            # torch reports a failed CPU allocation as RuntimeError. A process under a hard
            # memory cap (cgroup) is killed instead and never gets here.
            raise TensorReadError(
                path,
                f"there is not enough memory to read tensor {short_text(key)} "
                f"({info.nbytes} bytes). Close other programs and try again",
            ) from error
        if not finite:
            raise TensorReadError(
                path,
                f"tensor {short_text(key)} holds NaN or infinite values. The file is damaged: "
                "download or save it again",
            )
        return result

    def _load(self, info: TensorInfo, require_finite: bool) -> tuple[torch.Tensor, bool]:
        """The tensor as float32 and whether it passed the finite check (True when skipped)."""
        raw = bytearray(info.nbytes)
        self._handle.seek(_LENGTH_BYTES + self.header.header_size + info.data_offsets[0])
        if self._handle.readinto(raw) != info.nbytes:
            raise FileChanged(self.header.path)
        stored = torch.frombuffer(raw, dtype=_TORCH_DTYPES[info.dtype]).reshape(info.shape)
        result = stored.to(torch.float32, copy=True)
        finite = not require_finite or bool(torch.isfinite(result).all())
        return result, finite

    def _info(self, key: str) -> TensorInfo:
        path = self.header.path
        label = f"tensor {short_text(key)}"
        info = self.header.tensors.get(key)
        if info is None:
            raise TensorReadError(
                path, f"there is no {label}. The file is not what it was expected to be"
            )
        if info.dtype not in _TORCH_DTYPES:
            raise TensorReadError(
                path,
                f"{label} has dtype {info.dtype}, which is not a weight dtype this app reads "
                "(F32, F16, BF16 or F64)",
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

    Raises FileChanged if the size or the length prefix differ from the header, and ValueError
    if `max_tensor_bytes` is not positive. OSError from opening the file propagates unchanged.
    """
    if max_tensor_bytes <= 0:
        raise ValueError("max_tensor_bytes must be positive")
    if sys.byteorder != "little":  # pragma: no cover - safetensors is little-endian only
        raise TensorReadError(header.path, "this app reads model files on little-endian CPUs only")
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
