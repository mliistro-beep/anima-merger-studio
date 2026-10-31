"""Helpers of the block map tests: tiny LoRAs whose weights are constants that can be summed
by hand.

A module listed in `fills` gets value v in every element of its down and up matrices, so its
update is scale * rank * v^2 in every element and its energy has the closed form of
`module_energy`. Every other module is all zeros. Values are written as float32, so choose v
and the alpha among numbers that float32 holds exactly (0.5, 1, 2...).
"""

import struct
from collections.abc import Mapping
from pathlib import Path

from tests.st_files import write_safetensors
from tests.synthetic import (
    DEFAULT_RANK,
    LoraFormat,
    LoraModule,
    ModuleSet,
    kohya_module_name,
    lora_modules,
)

MLP = "blocks.5.mlp.layer1"


def _floats(count: int, value: float) -> bytes:
    return struct.pack(f"<{count}f", *([value] * count))


def module_energy(
    mod: LoraModule, value: float, *, rank: int = DEFAULT_RANK, alpha: float | None = None
) -> float:
    """||scale * up @ down||^2 of a constant-filled module: (scale * rank * v^2)^2 * out * in."""
    scale = (rank if alpha is None else alpha) / rank
    return (scale * rank * value * value) ** 2 * mod.out_dim * mod.in_dim


def find_module(path: str, *, modules: ModuleSet = "standard", **kwargs: object) -> LoraModule:
    """The synthetic module with this path (extras are not searched)."""
    found = [m for m in lora_modules(28, modules=modules, **kwargs) if m.path == path]  # type: ignore[arg-type]
    if not found:
        raise KeyError(path)
    return found[0]


def write_const_lora(
    path: Path,
    fills: Mapping[str, float] | None = None,
    *,
    fmt: LoraFormat = "kohya",
    modules: ModuleSet = "standard",
    text_encoder: bool = False,
    extras: Mapping[str, tuple[int, int]] | None = None,
    rank: int = DEFAULT_RANK,
    alpha: float | None = None,
    blocks: int = 28,
    nan_in: str | None = None,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a LoRA; `fills` maps a module path to its constant, `extras` adds modules outside
    the main blocks as path -> (out, in); `nan_in` puts a NaN in the down matrix of that path;
    `metadata` is the safetensors metadata (for example ss_epoch)."""
    fills = fills or {}
    everything = list(lora_modules(blocks, modules=modules, text_encoder=text_encoder))
    everything += [LoraModule(p, o, i) for p, (o, i) in (extras or {}).items()]
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for mod in everything:
        value = fills.get(mod.path, 0.0)
        if fmt == "kohya":
            name = kohya_module_name(mod)
            keys = (f"{name}.lora_down.weight", f"{name}.lora_up.weight")
            tensors[f"{name}.alpha"] = ("F32", ())
            data[f"{name}.alpha"] = struct.pack("<f", float(rank if alpha is None else alpha))
        else:
            keys = (
                f"diffusion_model.{mod.path}.lora_A.weight",
                f"diffusion_model.{mod.path}.lora_B.weight",
            )
        shapes = ((rank, mod.in_dim), (mod.out_dim, rank))
        for key, shape in zip(keys, shapes, strict=True):
            tensors[key] = ("F32", shape)
            data[key] = _floats(shape[0] * shape[1], value)
        if nan_in == mod.path:
            data[keys[0]] = struct.pack("<f", float("nan")) + data[keys[0]][4:]
    return write_safetensors(path, tensors, metadata, data=data)
