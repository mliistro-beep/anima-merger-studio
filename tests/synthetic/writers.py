"""Writers: generate a tiny checkpoint or LoRA file with the real key layout."""

import random
from collections.abc import Mapping
from pathlib import Path

from tests.st_files import write_safetensors
from tests.synthetic.dims import TINY_DIMS, SyntheticDims
from tests.synthetic.layout import (
    FORMAT_KOHYA,
    MODULES_STANDARD,
    PREFIX_BASE,
    Layout,
    checkpoint_layout,
    lora_layout,
)
from tests.synthetic.values import encode_scalar, encode_values

DEFAULT_DTYPE = "BF16"


def _write(
    path: Path,
    layout: Layout,
    *,
    dtype: str,
    values: str,
    seed: int,
    metadata: Mapping[str, str] | None,
    alpha: float | None = None,
    alpha_dtype: str | None = None,
) -> Path:
    """Write `layout` in order; one seeded generator feeds all tensors, so a seed fixes a file."""
    rng = random.Random(seed)
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for key, shape in layout.items():
        count = 1
        for dim in shape:
            count *= dim
        if key.endswith(".alpha"):
            kind = alpha_dtype or dtype
            data[key] = encode_scalar(kind, 0.0 if alpha is None else alpha)
        else:
            kind = dtype
            data[key] = encode_values(kind, count, values, rng)
        tensors[key] = (kind, shape)
    return write_safetensors(path, tensors, metadata, data=data)


def write_checkpoint(
    path: Path,
    *,
    blocks: int,
    prefix: str = PREFIX_BASE,
    dims: SyntheticDims = TINY_DIMS,
    dtype: str = DEFAULT_DTYPE,
    values: str = "zeros",
    seed: int = 0,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a tiny checkpoint (see checkpoint_layout) and return `path`."""
    layout = checkpoint_layout(blocks, prefix, dims)
    return _write(path, layout, dtype=dtype, values=values, seed=seed, metadata=metadata)


def _number(value: float) -> str:
    return f"{value:g}"


def write_lora(
    path: Path,
    *,
    blocks: int,
    fmt: str = FORMAT_KOHYA,
    modules: str = MODULES_STANDARD,
    text_encoder: bool = False,
    dims: SyntheticDims = TINY_DIMS,
    rank: int = 2,
    alpha: float | None = None,
    alpha_dtype: str | None = None,
    dtype: str = DEFAULT_DTYPE,
    values: str = "zeros",
    seed: int = 0,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a tiny LoRA (see lora_layout) and return `path`.

    kohya: `alpha` (default: the rank) is stored in every alpha tensor (dtype `alpha_dtype`,
    default `dtype`) and in the metadata, together with ss_network_module, ss_network_dim and
    ss_base_model_version. PEFT: no alpha tensor; `alpha`, if given, goes to the metadata
    ss_network_alpha. Entries of `metadata` replace the generated ones.
    """
    layout = lora_layout(blocks, fmt, modules, text_encoder, dims, rank)
    meta: dict[str, str] = {}
    if fmt == FORMAT_KOHYA:
        if alpha is None:
            alpha = float(rank)
        meta = {
            "ss_network_module": "networks.lora_anima",
            "ss_network_dim": str(rank),
            "ss_network_alpha": _number(alpha),
            "ss_base_model_version": "anima",
        }
    elif alpha is not None:
        meta["ss_network_alpha"] = _number(alpha)
    meta.update(metadata or {})
    return _write(
        path,
        layout,
        dtype=dtype,
        values=values,
        seed=seed,
        metadata=meta or None,
        alpha=alpha,
        alpha_dtype=alpha_dtype,
    )
