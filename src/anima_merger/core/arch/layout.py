"""Declarative key layout shared by the Anima generations (28, 40 and 52 blocks).

Each tensor is described by a `TensorSpec`: the key without prefix (the canonical key), the
shape as products of named sizes, and how it is classified (group, component, kind). The sizes
are not hard-coded: a spec with `defines` gives the value of a size from the file being read
(the first tensor of the layout that defines a symbol wins), and every other tensor is then
checked against it. So the tiny synthetic files and the real ones go through the same code, and
the relations of the real layout are data:

    C hidden width        T text width (llm_adapter)     A inner width of the adaLN modulation
    H DiT head dim        Ha llm_adapter head dim        V rows of llm_adapter.embed
    I x_embedder input    O final_layer output           S, Ps, Pt pos_embedder lengths

The layout of one main block, of the llm_adapter and of the fixed tensors is the same in every
generation known so far; a generation differs by the number of main blocks and by its extra
tensors (see profile.py).

Only the relations written in the shapes below are checked (detect.py lists what is and is not
checked): a size that no other tensor is tied to stays free. In particular the head count (H
against C), the adapter head dimension against T, the x_embedder input I, the final_layer output
O and the vocabulary V are free, and dtypes are never part of the layout.

The LoRA target table (module paths and their LoRA names) is built from the `kind == "linear"`
entries listed here by lora_names.py, and kept in `ArchProfile` (profile.py).
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

Dim = tuple[int, str]  # (factor, symbol): (3, "C") is 3 x hidden
Kind = Literal["linear", "norm", "bias", "embedding", "buffer", "opaque"]
Component = Literal["self_attn", "cross_attn", "mlp", "adaln"]

ADAPTER_BLOCKS = 6
MLP_RATIO = 4

C: Dim = (1, "C")
C2: Dim = (2, "C")
C3: Dim = (3, "C")
C4: Dim = (MLP_RATIO, "C")
T: Dim = (1, "T")
T4: Dim = (MLP_RATIO, "T")
A: Dim = (1, "A")
H: Dim = (1, "H")
HA: Dim = (1, "Ha")
V: Dim = (1, "V")
IN: Dim = (1, "I")
OUT: Dim = (1, "O")

# Plain words for each named size, used in messages.
SIZE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "C": "hidden width",
        "T": "text width",
        "A": "adaLN inner width",
        "H": "DiT head dimension",
        "Ha": "llm_adapter head dimension",
        "V": "llm_adapter vocabulary",
        "I": "x_embedder input width",
        "O": "final_layer output width",
        "S": "pos_embedder seq length",
        "Ps": "pos_embedder spatial range length",
        "Pt": "pos_embedder temporal range length",
    }
)

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "output_proj")


@dataclass(frozen=True)
class TensorSpec:
    """One tensor of the layout. In a template, `{n}` in path and group is the block index."""

    path: str
    shape: tuple[Dim, ...]
    group: str
    kind: Kind
    component: Component | None = None
    block: int | None = None
    defines: tuple[str | None, ...] = ()  # symbol given by each axis, None where it gives none

    def expected_shape(self, sizes: Mapping[str, int]) -> tuple[int, ...]:
        """The shape of this tensor given the named sizes (C, T, A...) of a file."""
        return tuple(factor * sizes[symbol] for factor, symbol in self.shape)

    def at(self, index: int, *, main_block: bool) -> "TensorSpec":
        """The template for block `index`; `block` is set only for main blocks."""
        return replace(
            self,
            path=self.path.format(n=index),
            group=self.group.format(n=index),
            block=index if main_block else None,
        )


Defines = tuple[str | None, ...]


def _blk(
    rel: str,
    shape: tuple[Dim, ...],
    kind: Kind,
    component: Component,
    defines: Defines = (),
) -> TensorSpec:
    return TensorSpec(f"blocks.{{n}}.{rel}", shape, "blocks.{n}", kind, component, None, defines)


def _fixed(
    path: str, shape: tuple[Dim, ...], group: str, kind: Kind, defines: Defines = ()
) -> TensorSpec:
    return TensorSpec(path, shape, group, kind, None, None, defines)


def _ada(path: str, shape: tuple[Dim, ...], defines: Defines = ()) -> TensorSpec:
    return _blk(path, shape, "linear", "adaln", defines)


def _main_block() -> tuple[TensorSpec, ...]:
    """The 20 tensors of one main block (`blocks.{n}.`)."""
    specs = [_blk(f"self_attn.{p}.weight", (C, C), "linear", "self_attn") for p in _PROJECTIONS]
    specs += [
        _blk("cross_attn.q_proj.weight", (C, C), "linear", "cross_attn"),
        _blk("cross_attn.k_proj.weight", (C, T), "linear", "cross_attn"),
        _blk("cross_attn.v_proj.weight", (C, T), "linear", "cross_attn"),
        _blk("cross_attn.output_proj.weight", (C, C), "linear", "cross_attn"),
        _blk("mlp.layer1.weight", (C4, C), "linear", "mlp"),
        _blk("mlp.layer2.weight", (C, C4), "linear", "mlp"),
        _blk("self_attn.q_norm.weight", (H,), "norm", "self_attn", ("H",)),
        _blk("self_attn.k_norm.weight", (H,), "norm", "self_attn"),
        _blk("cross_attn.q_norm.weight", (H,), "norm", "cross_attn"),
        _blk("cross_attn.k_norm.weight", (H,), "norm", "cross_attn"),
    ]
    for part in ("self_attn", "cross_attn", "mlp"):
        specs.append(_ada(f"adaln_modulation_{part}.1.weight", (A, C), ("A", None)))
        specs.append(_ada(f"adaln_modulation_{part}.2.weight", (C3, A)))
    return tuple(specs)


def _adapter_block() -> tuple[TensorSpec, ...]:
    """The 19 tensors of one llm_adapter block (`llm_adapter.blocks.{n}.`)."""

    def spec(rel: str, shape: tuple[Dim, ...], kind: Kind, defines: Defines = ()) -> TensorSpec:
        return _fixed(f"llm_adapter.blocks.{{n}}.{rel}", shape, "llm_adapter", kind, defines)

    specs = []
    for attn in ("self_attn", "cross_attn"):
        specs += [
            spec(f"{attn}.{p}.weight", (T, T), "linear")
            for p in ("q_proj", "k_proj", "v_proj", "o_proj")
        ]
        specs.append(spec(f"{attn}.q_norm.weight", (HA,), "norm", ("Ha",)))
        specs.append(spec(f"{attn}.k_norm.weight", (HA,), "norm"))
    specs += [
        spec("mlp.0.weight", (T4, T), "linear"),
        spec("mlp.0.bias", (T4,), "bias"),
        spec("mlp.2.weight", (T, T4), "linear"),
        spec("mlp.2.bias", (T,), "bias"),
    ]
    specs += [
        spec(f"{n}.weight", (T,), "norm") for n in ("norm_self_attn", "norm_cross_attn", "norm_mlp")
    ]
    return tuple(specs)


MAIN_BLOCK = _main_block()
ADAPTER_BLOCK = _adapter_block()

# Tensors that exist once per model, in every generation.
FIXED_TENSORS = (
    _fixed("x_embedder.proj.1.weight", (C, IN), "x_embedder", "linear", ("C", "I")),
    _fixed("t_embedder.1.linear_1.weight", (C, C), "t_embedder", "linear"),
    _fixed("t_embedder.1.linear_2.weight", (C3, C), "t_embedder", "linear"),
    _fixed("t_embedding_norm.weight", (C,), "t_embedder", "norm"),
    _fixed("final_layer.adaln_modulation.1.weight", (A, C), "final_layer", "linear"),
    _fixed("final_layer.adaln_modulation.2.weight", (C2, A), "final_layer", "linear"),
    _fixed("final_layer.linear.weight", (OUT, C), "final_layer", "linear", ("O", None)),
    _fixed("llm_adapter.embed.weight", (V, T), "llm_adapter", "embedding", ("V", None)),
    _fixed("llm_adapter.norm.weight", (T,), "llm_adapter", "norm"),
    _fixed("llm_adapter.out_proj.weight", (T, T), "llm_adapter", "linear", ("T", None)),
    _fixed("llm_adapter.out_proj.bias", (T,), "llm_adapter", "bias"),
)

# RoPE buffers of the 40 and 52 block generations: copied, never blended in a merge.
POS_EMBEDDER_TENSORS = (
    _fixed("pos_embedder.seq", ((1, "S"),), "pos_embedder", "buffer", ("S",)),
    _fixed("pos_embedder.dim_spatial_range", ((1, "Ps"),), "pos_embedder", "buffer", ("Ps",)),
    _fixed("pos_embedder.dim_temporal_range", ((1, "Pt"),), "pos_embedder", "buffer", ("Pt",)),
)
