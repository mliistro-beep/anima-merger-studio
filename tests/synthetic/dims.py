"""Dimensions of the Anima layout: the real ones and a tiny scaled-down set.

The structural relations of the real layout are kept in the tiny set (3C and 2C adaLN outputs,
4C MLP, the cross-attention k/v input being the text dimension, 28 text encoder layers), but
every field, the default LoRA rank and the derived widths (2C, 3C, MLP) get pairwise distinct
small values, so a transposed or swapped dimension in the generator or in the code under test
changes a shape and shows up. The text encoder widths are independent values here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SyntheticDims:
    """Sizes that define the shapes of a checkpoint and of a LoRA."""

    hidden: int  # C: width of the DiT blocks
    text: int  # T: width of the text side (llm_adapter, cross-attention k/v input)
    adaln: int  # A: inner width of the adaLN modulation
    head: int  # H: head dimension of the DiT q/k norms
    adapter_head: int  # head dimension of the llm_adapter q/k norms
    vocab: int  # rows of llm_adapter.embed
    mlp_ratio: int  # MLP expansion, both in the DiT and in the llm_adapter
    in_channels: int  # input of x_embedder
    out_channels: int  # output of final_layer.linear
    pos_seq: int  # lengths of the pos_embedder tensors (40 and 52 block generations)
    pos_spatial: int
    pos_temporal: int
    te_hidden: int  # text encoder (Qwen3 0.6B): hidden width
    te_q_out: int  # q_proj output = o_proj input
    te_kv_out: int  # k_proj and v_proj output
    te_mlp: int  # gate_proj and up_proj output = down_proj input
    te_layers: int  # text encoder layers (28 in the real model, kept in the tiny set)

    @property
    def mlp(self) -> int:
        """Inner width of the DiT MLP."""
        return self.mlp_ratio * self.hidden

    @property
    def adapter_mlp(self) -> int:
        """Inner width of the llm_adapter MLP."""
        return self.mlp_ratio * self.text


# Values read from the real headers (see DOCS/anima-format.md).
REAL_DIMS = SyntheticDims(
    hidden=2048,
    text=1024,
    adaln=256,
    head=128,
    adapter_head=64,
    vocab=32128,
    mlp_ratio=4,
    in_channels=68,
    out_channels=64,
    pos_seq=256,
    pos_spatial=21,
    pos_temporal=22,
    te_hidden=1024,
    te_q_out=2048,
    te_kv_out=1024,
    te_mlp=3072,
    te_layers=28,
)

# Small distinct values (the unit test checks that none repeats, rank and derived widths included).
TINY_DIMS = SyntheticDims(
    hidden=8,
    text=5,
    adaln=3,
    head=6,
    adapter_head=7,
    vocab=9,
    mlp_ratio=4,
    in_channels=10,
    out_channels=11,
    pos_seq=12,
    pos_spatial=13,
    pos_temporal=14,
    te_hidden=15,
    te_q_out=17,
    te_kv_out=18,
    te_mlp=19,
    te_layers=28,
)
