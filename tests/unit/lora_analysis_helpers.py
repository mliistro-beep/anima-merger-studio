"""Helpers of the LoRA analysis tests: tiny LoRAs with the real key layout, headers or weights.

`header_of` writes zero-filled BF16 tensors (distinct alphas, see lora_helpers.header_from) for
the header tests; `write_factors` writes the given down/up matrices as F32 for the weights tests.
"""

from collections.abc import Mapping
from pathlib import Path

import torch

from anima_merger.core.io import SafetensorsHeader
from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, encode_scalar
from tests.unit.lora_extract_helpers import encode
from tests.unit.lora_helpers import ALPHA_STEPS, Shapes, alpha_value, header_from, lora_shapes

assert ALPHA_STEPS == 100

T = TINY_DIMS.text
# Modules outside the main blocks (path -> (out, in)) with the sizes of the tiny layout.
EXTRAS: Mapping[str, tuple[int, int]] = {
    "llm_adapter.blocks.0.self_attn.q_proj": (T, T),
    "llm_adapter.blocks.2.mlp.0": (TINY_DIMS.adapter_mlp, T),
    "x_embedder.proj.1": (TINY_DIMS.hidden, TINY_DIMS.in_channels),
    "final_layer.linear": (TINY_DIMS.out_channels, TINY_DIMS.hidden),
}
BLOCK_MODULE = "blocks.3.self_attn.q_proj"
ADALN_MODULE = "blocks.3.adaln_modulation_mlp.2"


def module_keys(path: str, fmt: str) -> tuple[str, str, str | None]:
    """(down key, up key, alpha key or None) of a DiT module path."""
    if fmt == "peft":
        base = f"diffusion_model.{path}"
        return f"{base}.lora_A.weight", f"{base}.lora_B.weight", None
    base = "lora_unet_" + path.replace(".", "_")
    return f"{base}.lora_down.weight", f"{base}.lora_up.weight", f"{base}.alpha"


def add_module(
    shapes: Shapes, path: str, out_dim: int, in_dim: int, *, rank: int = 2, fmt: str = "kohya"
) -> None:
    down, up, alpha = module_keys(path, fmt)
    shapes[down], shapes[up] = (rank, in_dim), (out_dim, rank)
    if alpha is not None:
        shapes[alpha] = ()


def set_rank(shapes: Shapes, path: str, rank: int, fmt: str = "kohya") -> None:
    down, up, _ = module_keys(path, fmt)
    shapes[down] = (rank, shapes[down][1])
    shapes[up] = (shapes[up][0], rank)


def header_of(
    tmp_path: Path,
    *,
    blocks: int = 28,
    fmt: str = "kohya",
    modules: str = "with_adaln",
    text_encoder: bool = False,
    rank: int = 2,
    extras: Mapping[str, tuple[int, int]] | None = None,
    ranks: Mapping[str, int] | None = None,
    metadata: Mapping[str, str] | None = None,
    name: str = "lora.safetensors",
) -> SafetensorsHeader:
    shapes = lora_shapes(blocks, fmt=fmt, modules=modules, text_encoder=text_encoder, rank=rank)
    for path, (out_dim, in_dim) in (extras or {}).items():
        add_module(shapes, path, out_dim, in_dim, rank=rank, fmt=fmt)
    for path, wanted in (ranks or {}).items():
        set_rank(shapes, path, wanted, fmt)
    return header_from(tmp_path / name, shapes, metadata)


def expected_alpha(header: SafetensorsHeader, path: str) -> float:
    """The alpha header_from wrote for a kohya DiT module (by the order of the alpha keys)."""
    alphas = [k for k, info in header.tensors.items() if k.endswith(".alpha") and not info.shape]
    return alpha_value(alphas.index(module_keys(path, "kohya")[2]))  # type: ignore[arg-type]


def write_factors(
    path: Path,
    factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, float | None]],
    *,
    fmt: str = "kohya",
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """A LoRA with these (down, up, alpha) per module path, stored as F32. A path that starts
    with `layers.` is a text encoder module (kohya only). alpha None: no alpha tensor."""
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for module, (down, up, alpha) in factors.items():
        if module.startswith("layers."):
            stem = "lora_te_" + module.replace(".", "_")
            keys = (f"{stem}.lora_down.weight", f"{stem}.lora_up.weight", f"{stem}.alpha")
        else:
            keys = module_keys(module, fmt)  # type: ignore[assignment]
        for key, tensor in zip(keys[:2], (down, up), strict=True):
            tensors[key] = ("F32", tuple(tensor.shape))
            data[key] = encode(tensor, "F32")
        if alpha is not None and keys[2] is not None:
            tensors[keys[2]] = ("F32", ())
            data[keys[2]] = encode_scalar("F32", alpha)
    return write_safetensors(path, tensors, metadata, data=data)


def spectrum_factors(
    values: list[float], out_dim: int, in_dim: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """(down, up) whose product has exactly these singular values (up @ down = U diag(s) V^T):
    random orthonormal columns, the singular values all in `up`."""
    rank = len(values)
    generator = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(out_dim, rank, generator=generator, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(in_dim, rank, generator=generator, dtype=torch.float64))
    up = u * torch.tensor(values, dtype=torch.float64)
    return v.T.to(torch.float32).contiguous(), up.to(torch.float32).contiguous()


def dims_of(path: str) -> tuple[int, int]:
    """(out, in) of a module path of the tiny layout: main blocks, extras and text encoder."""
    from tests.synthetic import lora_modules

    if path in EXTRAS:
        return EXTRAS[path]
    for module in lora_modules(52, modules="with_adaln", text_encoder=True):
        if module.path == path:
            return module.out_dim, module.in_dim
    raise KeyError(path)


def random_factors(
    path: str, rank: int, seed: int, scale: float = 0.3
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random (down, up) of a module path, values of about `scale`."""
    out_dim, in_dim = dims_of(path)
    generator = torch.Generator().manual_seed(seed)
    down = scale * torch.randn(rank, in_dim, generator=generator)
    up = scale * torch.randn(out_dim, rank, generator=generator)
    return down, up


def dense_norm(down: torch.Tensor, up: torch.Tensor, alpha: float | None) -> float:
    """||scale * up @ down||_F from the full float64 matrix (the oracle); alpha None: scale 1."""
    scale = 1.0 if alpha is None else alpha / down.shape[0]
    return scale * float(torch.linalg.matrix_norm(up.double() @ down.double()))


def effective_rank(down: torch.Tensor, up: torch.Tensor, fraction: float) -> int:
    """The smallest rank whose singular values hold `fraction` of the energy, from the full SVD."""
    s = torch.linalg.svdvals(up.double() @ down.double()).square().tolist()
    total, running = sum(s), 0.0
    for count, value in enumerate(s, start=1):
        running += value
        if running >= fraction * total * (1 - 1e-9):
            return count
    return len(s)
