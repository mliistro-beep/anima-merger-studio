"""Key layout of Anima checkpoints and LoRAs as ordered {key: shape} mappings.

Nothing is written here: the same functions feed the writers and the tests that compare the
layout, with the REAL dims, against real headers.

Generations: 28 blocks (Anima 2B), 40 blocks (Anima-2.9B, adds the pos_embedder tensors) and
52 blocks (Anima-3.8B). The 52-block layout is PROVISIONAL: it is the 40-block layout with 52
blocks, to be confirmed against the real header in component M0.7. The semantic connector keys
of that generation are not generated.
"""

from dataclasses import dataclass

from tests.synthetic.dims import TINY_DIMS, SyntheticDims

ANIMA_2B = 28
ANIMA_2_9B = 40
ANIMA_3_8B = 52  # PROVISIONAL: 40-block layout with 52 blocks, to confirm in M0.7

PREFIX_BASE = "net."
PREFIX_AESTHETIC = "model.diffusion_model."

ADAPTER_BLOCKS = 6
FORMAT_KOHYA = "kohya"
FORMAT_PEFT = "peft"
MODULES_STANDARD = "standard"
MODULES_WITH_ADALN = "with_adaln"

Shape = tuple[int, ...]
Layout = dict[str, Shape]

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


def _main_block(index: int, dims: SyntheticDims) -> Layout:
    layout: Layout = {}
    for mod in _block_linears(dims):
        layout[f"blocks.{index}.{mod.path}.weight"] = (mod.out_dim, mod.in_dim)
    for attn in ("self_attn", "cross_attn"):
        layout[f"blocks.{index}.{attn}.q_norm.weight"] = (dims.head,)
        layout[f"blocks.{index}.{attn}.k_norm.weight"] = (dims.head,)
    return layout


def _adapter_block(index: int, dims: SyntheticDims) -> Layout:
    t = dims.text
    p = f"llm_adapter.blocks.{index}."
    layout: Layout = {}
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


def checkpoint_layout(
    blocks: int,
    prefix: str = PREFIX_BASE,
    dims: SyntheticDims = TINY_DIMS,
    *,
    pos_embedder: bool | None = None,
) -> Layout:
    """Ordered {key: shape} of a DiT checkpoint with `blocks` main blocks.

    The pos_embedder tensors exist in the 40-block generation and above (and are assumed for
    52 blocks, PROVISIONAL); `pos_embedder` overrides the default of "more than 28 blocks".
    """
    _check_blocks(blocks)
    c = dims.hidden
    layout: Layout = {}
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
    with_pos = blocks > ANIMA_2B if pos_embedder is None else pos_embedder
    if with_pos:
        layout.update(
            {
                "pos_embedder.seq": (dims.pos_seq,),
                "pos_embedder.dim_spatial_range": (dims.pos_spatial,),
                "pos_embedder.dim_temporal_range": (dims.pos_temporal,),
            }
        )
    return {prefix + key: shape for key, shape in layout.items()}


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
    modules: str = MODULES_STANDARD,
    text_encoder: bool = False,
    dims: SyntheticDims = TINY_DIMS,
) -> tuple[LoraModule, ...]:
    """The LoRA targets: DiT modules per block, then the text encoder ones if requested.

    The text encoder paths are relative to its own file ("layers.N...", key "model.layers.N...").
    """
    _check_blocks(blocks)
    if modules not in (MODULES_STANDARD, MODULES_WITH_ADALN):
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
    prefix = "lora_te_" if module.text_encoder else "lora_unet_"
    return prefix + module.path.replace(".", "_")


def lora_layout(
    blocks: int,
    fmt: str = FORMAT_KOHYA,
    modules: str = MODULES_STANDARD,
    text_encoder: bool = False,
    dims: SyntheticDims = TINY_DIMS,
    rank: int = 2,
) -> Layout:
    """Ordered {key: shape} of a LoRA: kohya (down, up and alpha per module) or PEFT (A and B)."""
    if fmt not in (FORMAT_KOHYA, FORMAT_PEFT):
        raise ValueError(f"unknown LoRA format {fmt!r}")
    if rank < 1:
        raise ValueError(f"rank must be at least 1, got {rank}")
    if text_encoder and fmt != FORMAT_KOHYA:
        raise ValueError("a text encoder part exists only in the kohya format")
    layout: Layout = {}
    for mod in lora_modules(blocks, modules, text_encoder, dims):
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
    return layout
