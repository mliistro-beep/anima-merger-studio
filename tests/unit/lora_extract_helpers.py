"""Helpers of the LoRA extraction tests: checkpoint pairs with known differences, a run, oracles.

A pair is a base checkpoint with random weights and a tuned copy of it in which chosen weights
got a known difference (a low-rank one, a random one, or none). The oracles read files with the
reference safetensors library and work in float64.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from anima_merger.core.io import read_header
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from tests.st_files import write_safetensors
from tests.synthetic import (
    PREFIX_BASE,
    TINY_DIMS,
    SyntheticDims,
    lora_modules,
    write_checkpoint,
)
from tests.unit.conversion_helpers import reference_tensors, stored

if TYPE_CHECKING:
    from anima_merger.core.lora_extract import LoraExtractResult

# Wider than the tiny set, so that a rank of 4 plus the oversample stays below the size of most
# modules and the randomized SVD is used (the tiny modules are all solved exactly).
WIDE_DIMS = SyntheticDims(
    **{**TINY_DIMS.__dict__, "hidden": 64, "text": 40, "adaln": 24, "head": 6}
)


def fixed(rank: int) -> RankRule:
    return RankRule(RankMethod.FIXED, None, rank)


def rule(method: RankMethod, param: float, max_rank: int = 64) -> RankRule:
    return RankRule(method, param, max_rank)


def make_base(
    folder: Path,
    name: str = "base.safetensors",
    *,
    blocks: int = 28,
    dims: SyntheticDims = TINY_DIMS,
    prefix: str = PREFIX_BASE,
    dtype: str = "F32",
    seed: int = 1,
    values: str = "random",
) -> Path:
    return write_checkpoint(
        folder / name,
        blocks=blocks,
        dims=dims,
        prefix=prefix,
        dtype=dtype,  # type: ignore[arg-type]
        values=values,  # type: ignore[arg-type]
        seed=seed,
    )


def low_rank(shape: tuple[int, ...], rank: int, seed: int, scale: float = 0.05) -> torch.Tensor:
    out, inn = shape
    generator = torch.Generator().manual_seed(seed)
    up = torch.randn(out, rank, generator=generator)
    down = torch.randn(rank, inn, generator=generator)
    return scale * (up @ down)


def full_rank(shape: tuple[int, ...], seed: int, scale: float = 0.05) -> torch.Tensor:
    out, inn = shape
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(out, inn, generator=generator)


def encode(values: torch.Tensor, dtype: str) -> bytes:
    kind = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}[dtype]
    return values.to(kind).contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def tuned_copy(
    base: Path,
    dest: Path,
    deltas: Mapping[str, torch.Tensor],
    *,
    prefix: str | None = None,
    raw: Mapping[str, bytes] | None = None,
) -> Path:
    """A copy of the base in which each canonical key of `deltas` got that difference added.

    `prefix` renames every key (another file prefix); `raw` replaces the bytes of some canonical
    keys. The weights keep the stored type of the base.
    """
    header = read_header(base)
    old = next(iter(header.tensors)).split("blocks.")[0]
    new = old if prefix is None else prefix
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    weights = reference_tensors(base) if deltas else {}
    for key, (dtype, shape, content) in stored(base).items():
        canonical = key.removeprefix(old)
        tensors[new + canonical] = (dtype, shape)
        data[new + canonical] = content
        if canonical in deltas:
            data[new + canonical] = encode(weights[key].float() + deltas[canonical].float(), dtype)
        if raw is not None and canonical in raw:
            data[new + canonical] = raw[canonical]
    return write_safetensors(dest, tensors, data=data)


def shape_of(base: Path, canonical: str) -> tuple[int, ...]:
    header = read_header(base)
    return next(i.shape for k, i in header.tensors.items() if k.endswith(canonical))


def module_keys(blocks: int = 28, *, modules: str = "standard") -> list[str]:
    """The canonical weight keys of the attention and MLP modules (and the adaLN ones)."""
    return [m.path + ".weight" for m in lora_modules(blocks, modules=modules)]  # type: ignore[arg-type]


def pair(
    folder: Path,
    *,
    blocks: int = 28,
    dims: SyntheticDims = TINY_DIMS,
    delta: Callable[[str, tuple[int, ...], int], torch.Tensor | None] | None = None,
    modules: str = "standard",
    dtype: str = "F32",
    prefix: str = PREFIX_BASE,
    tuned_prefix: str | None = None,
    values: str = "random",
) -> tuple[Path, Path]:
    """(base, tuned): `delta(key, shape, index)` is the difference of each module (None: none)."""
    base = make_base(folder, blocks=blocks, dims=dims, dtype=dtype, prefix=prefix, values=values)
    deltas: dict[str, torch.Tensor] = {}
    for index, key in enumerate(module_keys(blocks, modules=modules)):
        shape = shape_of(base, key)
        found = full_rank(shape, seed=100 + index) if delta is None else delta(key, shape, index)
        if found is not None:
            deltas[key] = found
    return base, tuned_copy(base, folder / "tuned.safetensors", deltas, prefix=tuned_prefix)


def request_for(base: Path, tuned: Path, rule_: RankRule | None = None, **options: Any) -> Any:
    from anima_merger.core.lora_extract_request import LoraExtractRequest

    kwargs = dict(options)
    if rule_ is not None:
        kwargs["rule"] = rule_
    return LoraExtractRequest(read_header(base), read_header(tuned), **kwargs)


def extract(
    folder: Path,
    base: Path,
    tuned: Path,
    rule_: RankRule | None = None,
    *,
    name: str = "out.safetensors",
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    protected: Sequence[Path] = (),
    **options: Any,
) -> tuple["LoraExtractResult", Path]:
    from anima_merger.core.lora_extract import extract_lora

    dest = folder / name
    result = extract_lora(
        request_for(base, tuned, rule_, **options),
        dest,
        protected=list(protected),
        progress=progress,
        cancel=cancel,
    )
    return result, dest


def truncated(update: torch.Tensor, rank: int) -> torch.Tensor:
    """The best rank-`rank` approximation of a dense update (Eckart-Young), in float64."""
    u, s, vh = torch.linalg.svd(update.double(), full_matrices=False)
    best: torch.Tensor = (u[:, :rank] * s[:rank]) @ vh[:rank]
    return best


def max_error(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest difference, relative to the largest value of `want`."""
    return float((got - want).abs().max()) / max(float(want.abs().max()), 1e-12)


def with_connector(source: Path, dest: Path) -> Path:
    """A copy of a 52-block checkpoint with the keys of the Semantic Connector added (zeros)."""
    from tests.unit.arch_helpers import CONNECTOR_KEYS

    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    prefix = next(iter(read_header(source).tensors)).split("blocks.")[0]
    for key, (dtype, shape, content) in stored(source).items():
        tensors[key] = (dtype, shape)
        data[key] = content
    for key, shape in CONNECTOR_KEYS.items():
        tensors[prefix + key] = ("F32", shape)
    return write_safetensors(dest, tensors, data=data)


def error_of(call: Callable[[], object]) -> BaseException | None:
    """The exception `call` raises, or None: lets a test assert on the type (an assertion that
    fails with a clear message) instead of stopping on an unexpected exception."""
    try:
        call()
    except Exception as error:  # noqa: BLE001 - the test looks at the type
        return error
    return None


def retype_copy(source: Path, dest: Path, changes: Mapping[str, str]) -> Path:
    """A copy of a float32 checkpoint in which the canonical keys of `changes` are stored in
    another float type (F16, BF16, F32), rounded."""
    header = read_header(source)
    old = next(iter(header.tensors)).split("blocks.")[0]
    weights = reference_tensors(source)
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for key, (dtype, shape, content) in stored(source).items():
        kind = changes.get(key.removeprefix(old), dtype)
        tensors[key] = (kind, shape)
        data[key] = content if kind == dtype else encode(weights[key].float(), kind)
    return write_safetensors(dest, tensors, data=data)
