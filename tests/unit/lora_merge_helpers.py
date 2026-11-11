"""Helpers of the LoRA merge tests: tiny LoRAs, a request, and an independent oracle.

The oracle reads LoRA files with the reference safetensors library and builds, in float64, the
dense update of every module (scale * up @ down, scale = alpha / rank, 1 without an alpha tensor).
It knows the key names from the synthetic generator, not from the code under test.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from anima_merger.core.io import read_header
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry
from anima_merger.core.weights import BlockWeights
from tests.synthetic import kohya_module_name, lora_modules, write_lora
from tests.unit.conversion_helpers import reference_tensors

if TYPE_CHECKING:
    from anima_merger.core.lora_merge import LoraMergeResult

_PEFT_PREFIX = "diffusion_model."


def make_lora(
    folder: Path,
    name: str = "a.safetensors",
    *,
    blocks: int = 28,
    fmt: str = "kohya",
    modules: str = "standard",
    rank: int = 2,
    alpha: float | None = None,
    seed: int = 1,
    text_encoder: bool = False,
    dtype: str = "F32",
    metadata: dict[str, str] | None = None,
) -> Path:
    return write_lora(
        folder / name,
        blocks=blocks,
        fmt=fmt,  # type: ignore[arg-type]
        modules=modules,  # type: ignore[arg-type]
        rank=rank,
        alpha=alpha,
        dtype=dtype,  # type: ignore[arg-type]
        values="random",
        seed=seed,
        text_encoder=text_encoder,
        metadata=metadata,
    )


def entry(
    path: Path,
    strength: float = 1.0,
    weights: BlockWeights | None = None,
    source_blocks: int | None = None,
) -> MergeEntry:
    return MergeEntry(read_header(path), strength, weights, source_blocks)


def request_for(entries: Sequence[MergeEntry], **options: Any) -> LoraMergeRequest:
    return LoraMergeRequest(tuple(entries), **options)


def merge(
    folder: Path,
    entries: Sequence[MergeEntry],
    *,
    name: str = "out.safetensors",
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    protected: Sequence[Path] = (),
    **options: Any,
) -> tuple["LoraMergeResult", Path]:
    from anima_merger.core.lora_merge import merge_loras

    dest = folder / name
    result = merge_loras(
        request_for(entries, **options),
        dest,
        protected=list(protected),
        progress=progress,
        cancel=cancel,
    )
    return result, dest


def dense_updates(path: Path, blocks: int | None = None) -> dict[str, torch.Tensor]:
    """module path -> dense float64 update (scale * up @ down) of a kohya or PEFT file.

    DiT modules are keyed `blocks.N...`, text encoder modules `layers.N...`; only modules that
    the file has are returned. `blocks` is the block count to look for (default: the
    largest generation, 52).
    """
    tensors = reference_tensors(path)
    result: dict[str, torch.Tensor] = {}
    known = lora_modules(blocks or 52, modules="with_adaln", text_encoder=True)
    for module in known:
        stem = kohya_module_name(module)
        peft = f"{_PEFT_PREFIX}{module.path}"
        if f"{stem}.lora_down.weight" in tensors:
            down, up = tensors[f"{stem}.lora_down.weight"], tensors[f"{stem}.lora_up.weight"]
            alpha = tensors.get(f"{stem}.alpha")
        elif f"{peft}.lora_A.weight" in tensors:
            down, up = tensors[f"{peft}.lora_A.weight"], tensors[f"{peft}.lora_B.weight"]
            alpha = tensors.get(f"{peft}.alpha")
        else:
            continue
        scale = 1.0 if alpha is None else float(alpha) / down.shape[0]
        result[module.path] = scale * (up.double() @ down.double())
    return result


def module_ranks(path: Path, blocks: int | None = None) -> dict[str, int]:
    """module path -> rank of the file's module (the first dimension of its down matrix)."""
    tensors = reference_tensors(path)
    ranks: dict[str, int] = {}
    for module in lora_modules(blocks or 52, modules="with_adaln", text_encoder=True):
        for key in (
            f"{kohya_module_name(module)}.lora_down.weight",
            f"{_PEFT_PREFIX}{module.path}.lora_A.weight",
        ):
            if key in tensors:
                ranks[module.path] = tensors[key].shape[0]
    return ranks


def expected_sum(
    paths_and_weights: Sequence[tuple[Path, float]], blocks: int | None = None
) -> dict[str, torch.Tensor]:
    """module path -> sum of weight * dense update over the files that have the module."""
    total: dict[str, torch.Tensor] = {}
    for path, weight in paths_and_weights:
        for module, update in dense_updates(path, blocks).items():
            total[module] = total.get(module, torch.zeros_like(update)) + weight * update
    return total


def assert_updates_close(
    got: dict[str, torch.Tensor], want: dict[str, torch.Tensor], *, rtol: float = 1e-4
) -> None:
    assert set(got) == set(want)
    for module, expected in want.items():
        scale = max(float(expected.abs().max()), 1e-12)
        error = float((got[module] - expected).abs().max())
        assert error <= rtol * scale, f"{module}: error {error} against scale {scale}"
