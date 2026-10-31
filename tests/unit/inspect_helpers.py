"""Helpers of the inspect tests: tiny Qwen3-like text encoder files and small file trees."""

from pathlib import Path

from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, SyntheticDims

Shapes = dict[str, tuple[int, ...]]
TE_HEAD = 3  # head dimension of the q/k norms of the tiny text encoder
TE_VOCAB = 21


def te_shapes(dims: SyntheticDims = TINY_DIMS) -> Shapes:
    """The 310 keys of the Qwen3 0.6B layout with the tiny text encoder sizes, written by hand."""
    e, q, k, f = dims.te_hidden, dims.te_q_out, dims.te_kv_out, dims.te_mlp
    shapes: Shapes = {"model.embed_tokens.weight": (TE_VOCAB, e)}
    for n in range(dims.te_layers):
        base = f"model.layers.{n}."
        shapes |= {
            base + "input_layernorm.weight": (e,),
            base + "self_attn.q_proj.weight": (q, e),
            base + "self_attn.k_proj.weight": (k, e),
            base + "self_attn.v_proj.weight": (k, e),
            base + "self_attn.o_proj.weight": (e, q),
            base + "self_attn.q_norm.weight": (TE_HEAD,),
            base + "self_attn.k_norm.weight": (TE_HEAD,),
            base + "post_attention_layernorm.weight": (e,),
            base + "mlp.gate_proj.weight": (f, e),
            base + "mlp.up_proj.weight": (f, e),
            base + "mlp.down_proj.weight": (e, f),
        }
    shapes["model.norm.weight"] = (e,)
    return shapes


def write_text_encoder(path: Path, shapes: Shapes | None = None) -> Path:
    """Write a tiny text encoder (zero-filled BF16) with the given or the default shapes."""
    layout = te_shapes() if shapes is None else shapes
    return write_safetensors(path, {key: ("BF16", shape) for key, shape in layout.items()})
