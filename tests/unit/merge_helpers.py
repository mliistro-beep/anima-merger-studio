"""Helpers of the merge tests: tiny checkpoints, a request for them, and an independent oracle."""

import math
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.merge_ckpt import merge_checkpoints
from anima_merger.core.merge_request import MergeRequest, MergeResult
from anima_merger.core.weights import BlockWeights
from tests.synthetic import PREFIX_BASE, write_checkpoint
from tests.unit.conversion_helpers import Stored, reference_tensors, stored


def ckpt(
    folder: Path,
    name: str,
    *,
    blocks: int = 28,
    seed: int = 1,
    dtype: str = "BF16",
    prefix: str = PREFIX_BASE,
    values: str = "random",
    metadata: dict[str, str] | None = None,
) -> Path:
    return write_checkpoint(
        folder / name,
        blocks=blocks,
        seed=seed,
        dtype=dtype,  # type: ignore[arg-type]
        prefix=prefix,
        values=values,  # type: ignore[arg-type]
        metadata=metadata,
    )


def request_for(
    paths: list[Path], method: str = "weighted_sum", *, weights: BlockWeights | None = None,
    glob: float = 0.5, **options: Any,
) -> MergeRequest:  # fmt: skip
    headers = tuple(read_header(path) for path in paths)
    if weights is None:
        weights = BlockWeights(detect_anima(headers[0]).profile, global_weight=glob)
    return MergeRequest(method=method, inputs=headers, weights=weights, **options)


def weights_for(path: Path, glob: float = 0.0) -> BlockWeights:
    return BlockWeights(detect_anima(read_header(path)).profile, global_weight=glob)


def merge(
    folder: Path,
    paths: list[Path],
    *,
    name: str = "out.safetensors",
    method: str = "weighted_sum",
    weights: BlockWeights | None = None,
    glob: float = 0.5,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    **options: Any,
) -> tuple[MergeResult, Path]:
    dest = folder / name
    request = request_for(paths, method, weights=weights, glob=glob, **options)
    result = merge_checkpoints(request, dest, protected=[], progress=progress, cancel=cancel)
    return result, dest


def block_of(key: str) -> int | None:
    """The main block of a file key such as net.blocks.5.mlp.layer1.weight, else None."""
    parts = key.split(".")
    if "blocks" in parts and parts[parts.index("blocks") - 1] != "llm_adapter":
        return int(parts[parts.index("blocks") + 1])
    return None


@lru_cache(maxsize=64)
def _stored_at(path: Path, size: int, mtime_ns: int) -> Stored:
    return stored(path)


def stored_cached(path: Path) -> Stored:
    """`stored(path)`, parsed once while the file is unchanged (its size and time are the key)."""
    info = path.stat()
    return _stored_at(path, info.st_size, info.st_mtime_ns)


def same_bytes(left: Path, right: Path, key_left: str, key_right: str | None = None) -> bool:
    return stored_cached(left)[key_left] == stored_cached(right)[key_right or key_left]


def cosine_oracle(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine of two tensors in float64, written independently of core.methods."""
    x, y = a.to(torch.float64).flatten(), b.to(torch.float64).flatten()
    return float((x @ y) / math.sqrt(float((x @ x) * (y @ y))))


def expect_blend(
    folder: Path, out: Path, a: Path, b: Path, weight: float, keys: Callable[[str], bool]
) -> None:
    """Every tensor of `out` whose key satisfies `keys` is a*(1-w)+b*w (float64 oracle)."""
    got, ta, tb = reference_tensors(out), reference_tensors(a), reference_tensors(b)
    checked = 0
    for key, value in got.items():
        if keys(key):
            expected = ta[key].double() * (1 - weight) + tb[key].double() * weight
            torch.testing.assert_close(value.double(), expected, rtol=1e-2, atol=1e-3)
            checked += 1
    assert checked > 0


def with_opposite_block(source: Path, donor: Path, dest: Path, block: int) -> Path:
    """`donor` with every F32 tensor of `block` replaced by minus the tensor of `source`: those
    tensors have a similarity of -1 with `source`, the lowest there can be."""
    from tests.st_files import write_safetensors

    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    own = stored(source)
    for name, (dtype, shape, raw) in stored(donor).items():
        tensors[name] = (dtype, shape)
        if block_of(name) == block:
            values = torch.frombuffer(bytearray(own[name][2]), dtype=torch.float32)
            data[name] = (-values).numpy().tobytes()
        else:
            data[name] = raw
    return write_safetensors(dest, tensors, data=data)
