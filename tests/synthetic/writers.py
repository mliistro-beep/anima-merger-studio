"""Writers: generate a tiny checkpoint or LoRA file with the real key layout."""

import random
from collections.abc import Mapping
from pathlib import Path

from tests.st_files import write_safetensors
from tests.synthetic.dims import TINY_DIMS, SyntheticDims
from tests.synthetic.layout import (
    DEFAULT_RANK,
    FORMAT_KOHYA,
    FORMAT_PEFT,
    MODULES_STANDARD,
    PREFIX_BASE,
    Layout,
    LoraFormat,
    ModuleSet,
    checkpoint_layout,
    lora_layout,
)
from tests.synthetic.values import Dtype, ValueMode, check_scalar, encode_scalar, encode_values

DEFAULT_DTYPE: Dtype = "BF16"


def _write(
    path: Path,
    layout: Layout,
    *,
    dtype: Dtype,
    values: ValueMode,
    seed: int,
    metadata: Mapping[str, str] | None,
    alpha: float = 0.0,
    alpha_dtype: Dtype | None = None,
) -> Path:
    """Write `layout` in order; one seeded generator feeds all tensors, so a seed fixes a file.

    A tensor with shape () is a kohya alpha: it holds `alpha` (dtype `alpha_dtype`, default
    `dtype`) and draws nothing from the generator.
    """
    rng = random.Random(seed)
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for key, shape in layout.items():
        count = 1
        for dim in shape:
            count *= dim
        if shape == ():
            kind = alpha_dtype or dtype
            data[key] = encode_scalar(kind, alpha)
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
    pos_embedder: bool | None = None,
    dtype: Dtype = DEFAULT_DTYPE,
    values: ValueMode = "zeros",
    seed: int = 0,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a tiny checkpoint (see checkpoint_layout, which explains `pos_embedder`)."""
    layout = checkpoint_layout(blocks, prefix=prefix, dims=dims, pos_embedder=pos_embedder)
    return _write(path, layout, dtype=dtype, values=values, seed=seed, metadata=metadata)


def _number(value: float) -> str:
    """Metadata text of an alpha: "2" for 2.0, otherwise repr(float), which round-trips."""
    check_scalar("F32", value)  # also refuses NaN and Inf
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


def write_lora(
    path: Path,
    *,
    blocks: int,
    fmt: LoraFormat = FORMAT_KOHYA,
    modules: ModuleSet = MODULES_STANDARD,
    text_encoder: bool = False,
    dims: SyntheticDims = TINY_DIMS,
    rank: int = DEFAULT_RANK,
    alpha: float | None = None,
    alpha_dtype: Dtype | None = None,
    dtype: Dtype = DEFAULT_DTYPE,
    values: ValueMode = "zeros",
    seed: int = 0,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a tiny LoRA (see lora_layout) and return `path`.

    kohya: `alpha` (default: the rank) is stored in every alpha tensor (dtype `alpha_dtype`,
    default `dtype`) and in the metadata, together with ss_network_module, ss_network_dim and
    ss_base_model_version. PEFT: no alpha tensor, so `alpha_dtype` is refused (ValueError);
    `alpha`, if given, goes to the metadata ss_network_alpha. Entries of `metadata` replace the
    generated ones.

    The metadata alpha is text with full precision ("2" for an integer value, otherwise
    repr(float), which round-trips); the alpha tensor is stored in `alpha_dtype`, so with BF16
    (the default) it is truncated to 8 bits of mantissa and can differ from the metadata.
    """
    if fmt == FORMAT_PEFT and alpha_dtype is not None:
        raise ValueError("alpha_dtype has no effect in the PEFT format (no alpha tensor)")
    layout = lora_layout(
        blocks, fmt=fmt, modules=modules, text_encoder=text_encoder, dims=dims, rank=rank
    )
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
        alpha=0.0 if alpha is None else alpha,
        alpha_dtype=alpha_dtype,
    )
