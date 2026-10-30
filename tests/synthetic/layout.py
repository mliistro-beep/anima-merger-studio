"""Key layout of Anima checkpoints and LoRAs as ordered {key: shape} mappings.

Nothing is written here: the same functions feed the writers and the tests that compare the
layout, with the REAL dims, against real headers.

Generations: 28 blocks (Anima 2B), 40 blocks (Anima-2.9B, adds the pos_embedder tensors) and
52 blocks (Anima-3.8B, same layout as the 40-block one with 52 blocks). The 52-block layout was
confirmed on the real Anima-3.8B header on 2026-10-30: key set and shapes are exactly the ones
generated here with REAL_DIMS (1168 tensors, BF16). The semantic connector keys that a later
generation may add are not generated.

The ORDER of the keys is part of the contract: the writers draw seeded random content tensor by
tensor in layout order, so reordering keys changes the bytes of every seeded file. The layouts
are returned as read-only mappings, so a test cannot alter a layout shared with other tests.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, get_args

from tests.synthetic.dims import TINY_DIMS, SyntheticDims

ANIMA_2B = 28
ANIMA_2_9B = 40
ANIMA_3_8B = 52  # confirmed on the real Anima-3.8B header, 2026-10-30

PREFIX_BASE = "net."
PREFIX_AESTHETIC = "model.diffusion_model."

ADAPTER_BLOCKS = 6
DEFAULT_RANK = 2

LoraFormat = Literal["kohya", "peft"]
ModuleSet = Literal["standard", "with_adaln"]
FORMAT_KOHYA: LoraFormat = "kohya"
FORMAT_PEFT: LoraFormat = "peft"
MODULES_STANDARD: ModuleSet = "standard"
MODULES_WITH_ADALN: ModuleSet = "with_adaln"
_FORMATS: tuple[str, ...] = get_args(LoraFormat)
_MODULE_SETS: tuple[str, ...] = get_args(ModuleSet)
# Generations whose pos_embedder presence is known from real files.
_POS_EMBEDDER_BY_BLOCKS = {ANIMA_2B: False, ANIMA_2_9B: True, ANIMA_3_8B: True}

Shape = tuple[int, ...]
Layout = Mapping[str, Shape]

_ADALN_PARTS = ("self_attn", "cross_attn", "mlp")
_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "output_proj")


@dataclass(frozen=True)
class LoraModule:
    """One LoRA target: `path` is the checkpoint key without prefix and ".weight"."""

    path: str
    out_dim: int
    in_dim: int
    text_encoder: bool = False
    adaln: bool = False


def _block_linears(dims: SyntheticDims) -> list[LoraModule]:
    """The 16 linear weights of a main block, relative to the block."""
    c, t, a = dims.hidden, dims.text, dims.adaln
    mods = [LoraModule(f"self_attn.{p}", c, c) for p in _ATTN_PROJS]
    mods += [
        LoraModule("cross_attn.q_proj", c, c),
        LoraModule("cross_attn.k_proj", c, t),
        LoraModule("cross_attn.v_proj", c, t),
        LoraModule("cross_attn.output_proj", c, c),
        LoraModule("mlp.layer1", dims.mlp, c),
        LoraModule("mlp.layer2", c, dims.mlp),
    ]
    for part in _ADALN_PARTS:
        mods.append(LoraModule(f"adaln_modulation_{part}.1", a, c, adaln=True))
        mods.append(LoraModule(f"adaln_modulation_{part}.2", 3 * c, a, adaln=True))
    return mods


def _check_blocks(blocks: int) -> None:
    if blocks < 1:
        raise ValueError(f"blocks must be at least 1, got {blocks}")


def _main_block(index: int, dims: SyntheticDims) -> dict[str, Shape]:
    layout: dict[str, Shape] = {}
    for mod in _block_linears(dims):
        layout[f"blocks.{index}.{mod.path}.weight"] = (mod.out_dim, mod.in_dim)
    for attn in ("self_attn", "cross_attn"):
        layout[f"blocks.{index}.{attn}.q_norm.weight"] = (dims.head,)
        layout[f"blocks.{index}.{attn}.k_norm.weight"] = (dims.head,)
    return layout


def _adapter_block(index: int, dims: SyntheticDims) -> dict[str, Shape]:
    t = dims.text
    p = f"llm_adapter.blocks.{index}."
    layout: dict[str, Shape] = {}
    for attn in ("self_attn", "cross_attn"):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            layout[f"{p}{attn}.{proj}.weight"] = (t, t)
        layout[f"{p}{attn}.q_norm.weight"] = (dims.adapter_head,)
        layout[f"{p}{attn}.k_norm.weight"] = (dims.adapter_head,)
    layout[f"{p}mlp.0.weight"] = (dims.adapter_mlp, t)
    layout[f"{p}mlp.0.bias"] = (dims.adapter_mlp,)
    layout[f"{p}mlp.2.weight"] = (t, dims.adapter_mlp)
    layout[f"{p}mlp.2.bias"] = (t,)
    for norm in ("norm_self_attn", "norm_cross_attn", "norm_mlp"):
        layout[f"{p}{norm}.weight"] = (t,)
    return layout


def _with_pos_embedder(blocks: int, pos_embedder: bool | None) -> bool:
    if pos_embedder is not None:
        return pos_embedder
    known = _POS_EMBEDDER_BY_BLOCKS.get(blocks)
    if known is None:
        raise ValueError(
            f"pos_embedder must be given for {blocks} blocks: the default exists only for "
            f"the real generations ({', '.join(map(str, _POS_EMBEDDER_BY_BLOCKS))} blocks)"
        )
    return known


def checkpoint_layout(
    blocks: int,
    *,
    prefix: str = PREFIX_BASE,
    dims: SyntheticDims = TINY_DIMS,
    pos_embedder: bool | None = None,
) -> Layout:
    """Read-only ordered {key: shape} of a DiT checkpoint with `blocks` main blocks.

    `pos_embedder` says whether the three pos_embedder tensors exist (the generation). The
    default comes from the real generations (28 blocks: no, 40 and 52 blocks: yes); any other
    block count without an explicit choice raises ValueError, so a tiny test file is never
    given one silently.
    """
    _check_blocks(blocks)
    with_pos = _with_pos_embedder(blocks, pos_embedder)
    c = dims.hidden
    layout: dict[str, Shape] = {}
    for i in range(blocks):
        layout.update(_main_block(i, dims))
    layout.update(
        {
            "final_layer.adaln_modulation.1.weight": (dims.adaln, c),
            "final_layer.adaln_modulation.2.weight": (2 * c, dims.adaln),
            "final_layer.linear.weight": (dims.out_channels, c),
            "t_embedder.1.linear_1.weight": (c, c),
            "t_embedder.1.linear_2.weight": (3 * c, c),
            "t_embedding_norm.weight": (c,),
            "x_embedder.proj.1.weight": (c, dims.in_channels),
        }
    )
    for j in range(ADAPTER_BLOCKS):
        layout.update(_adapter_block(j, dims))
    layout.update(
        {
            "llm_adapter.embed.weight": (dims.vocab, dims.text),
            "llm_adapter.norm.weight": (dims.text,),
            "llm_adapter.out_proj.weight": (dims.text, dims.text),
            "llm_adapter.out_proj.bias": (dims.text,),
        }
    )
    if with_pos:
        layout.update(
            {
                "pos_embedder.seq": (dims.pos_seq,),
                "pos_embedder.dim_spatial_range": (dims.pos_spatial,),
                "pos_embedder.dim_temporal_range": (dims.pos_temporal,),
            }
        )
    return MappingProxyType({prefix + key: shape for key, shape in layout.items()})


def _text_encoder_modules(dims: SyntheticDims) -> list[LoraModule]:
    h, q, kv, i = dims.te_hidden, dims.te_q_out, dims.te_kv_out, dims.te_mlp
    per_layer = [
        ("self_attn.q_proj", q, h),
        ("self_attn.k_proj", kv, h),
        ("self_attn.v_proj", kv, h),
        ("self_attn.o_proj", h, q),
        ("mlp.gate_proj", i, h),
        ("mlp.up_proj", i, h),
        ("mlp.down_proj", h, i),
    ]
    return [
        LoraModule(f"layers.{n}.{rel}", out, inn, text_encoder=True)
        for n in range(dims.te_layers)
        for rel, out, inn in per_layer
    ]


def lora_modules(
    blocks: int,
    *,
    modules: ModuleSet = MODULES_STANDARD,
    text_encoder: bool = False,
    dims: SyntheticDims = TINY_DIMS,
) -> tuple[LoraModule, ...]:
    """The LoRA targets: DiT modules per block, then the text encoder ones if requested.

    The text encoder paths are relative to its own file ("layers.N...", key "model.layers.N...").
    """
    _check_blocks(blocks)
    if modules not in _MODULE_SETS:
        raise ValueError(f"unknown module set {modules!r}")
    linears = [m for m in _block_linears(dims) if modules == MODULES_WITH_ADALN or not m.adaln]
    mods = [
        LoraModule(f"blocks.{i}.{m.path}", m.out_dim, m.in_dim, adaln=m.adaln)
        for i in range(blocks)
        for m in linears
    ]
    if text_encoder:
        mods += _text_encoder_modules(dims)
    return tuple(mods)


def kohya_module_name(module: LoraModule) -> str:
    """Kohya name of a module, without suffix: "lora_unet_" or "lora_te_" + path with "_"."""
    prefix = "lora_te_" if module.text_encoder else "lora_unet_"
    return prefix + module.path.replace(".", "_")


def lora_layout(
    blocks: int,
    *,
    fmt: LoraFormat = FORMAT_KOHYA,
    modules: ModuleSet = MODULES_STANDARD,
    text_encoder: bool = False,
    dims: SyntheticDims = TINY_DIMS,
    rank: int = DEFAULT_RANK,
) -> Layout:
    """Read-only ordered {key: shape} of a LoRA: kohya (alpha, down, up) or PEFT (A and B).

    In the kohya format the alpha of every module is a scalar tensor, shape ().
    """
    if fmt not in _FORMATS:
        raise ValueError(f"unknown LoRA format {fmt!r}")
    if rank < 1:
        raise ValueError(f"rank must be at least 1, got {rank}")
    if text_encoder and fmt != FORMAT_KOHYA:
        raise ValueError("a text encoder part exists only in the kohya format")
    layout: dict[str, Shape] = {}
    for mod in lora_modules(blocks, modules=modules, text_encoder=text_encoder, dims=dims):
        down, up = (rank, mod.in_dim), (mod.out_dim, rank)
        if fmt == FORMAT_KOHYA:
            name = kohya_module_name(mod)
            layout[f"{name}.alpha"] = ()
            layout[f"{name}.lora_down.weight"] = down
            layout[f"{name}.lora_up.weight"] = up
        else:
            name = f"diffusion_model.{mod.path}"
            layout[f"{name}.lora_A.weight"] = down
            layout[f"{name}.lora_B.weight"] = up
    return MappingProxyType(layout)
