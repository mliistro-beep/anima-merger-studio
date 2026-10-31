"""The text encoder of Anima (Qwen3 0.6B base) as data, and the profile built from it.

Anima reads its prompt with a Qwen3 0.6B base model, a separate file (`qwen_3_06b_base.safetensors`,
310 tensors, prefix `model.`). Only the parts a LoRA can touch matter here: the layout is written
like the DiT one (layout.py), as `TensorSpec` with products of named sizes, and covers every key
of the real file so a later step can compare it with one:

    E hidden width    Q query width (16 heads)    K key and value width (8 heads)
    D head dimension  F MLP width                 V vocabulary

The head counts are not part of the layout: Q and K are free sizes, as the DiT head dimension is.
The canonical keys keep the `model.` prefix of the file. A kohya LoRA names a module without it
(`lora_te_layers_0_mlp_down_proj` is `model.layers.0.mlp.down_proj`), see lora_names.py.

The layer count is a row of data (`QWEN3_0_6B`); the targets are the seven linears of each layer.
They were seen in a real LoRA (sd-scripts); that a loader applies them for Anima is not verified.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

from anima_merger.core.arch.layout import Dim, Kind, TensorSpec
from anima_merger.core.arch.lora_names import LoraTarget, build_lora_targets

TE_GROUP = "text_encoder"
KEY_PREFIX = "model."

E: Dim = (1, "E")
Q: Dim = (1, "Q")
K: Dim = (1, "K")
D: Dim = (1, "D")
F: Dim = (1, "F")
V: Dim = (1, "V")

# Plain words for each named size, used in messages.
TE_SIZE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "E": "hidden width",
        "Q": "query width",
        "K": "key and value width",
        "D": "head dimension",
        "F": "MLP width",
        "V": "vocabulary",
    }
)


@dataclass(frozen=True)
class TextEncoderSpec:
    """One text encoder known to the app."""

    name: str  # profile name, e.g. "qwen3-0.6b"
    label: str  # how messages call it
    layers: int


QWEN3_0_6B = TextEncoderSpec("qwen3-0.6b", "Qwen3 0.6B (the text encoder of Anima)", 28)


def _layer(
    rel: str, shape: tuple[Dim, ...], kind: Kind, defines: tuple[str | None, ...] = ()
) -> TensorSpec:
    return TensorSpec(f"{KEY_PREFIX}layers.{{n}}.{rel}", shape, TE_GROUP, kind, defines=defines)


def _layer_template() -> tuple[TensorSpec, ...]:
    """The 11 tensors of one layer (`model.layers.{n}.`), in the order the layer uses them.

    Real files sort their keys alphabetically, so compare key sets, not key order.
    """
    return (
        _layer("input_layernorm.weight", (E,), "norm"),
        _layer("self_attn.q_proj.weight", (Q, E), "linear", ("Q", "E")),
        _layer("self_attn.k_proj.weight", (K, E), "linear", ("K", None)),
        _layer("self_attn.v_proj.weight", (K, E), "linear"),
        _layer("self_attn.o_proj.weight", (E, Q), "linear"),
        _layer("self_attn.q_norm.weight", (D,), "norm", ("D",)),
        _layer("self_attn.k_norm.weight", (D,), "norm"),
        _layer("post_attention_layernorm.weight", (E,), "norm"),
        _layer("mlp.gate_proj.weight", (F, E), "linear", ("F", None)),
        _layer("mlp.up_proj.weight", (F, E), "linear"),
        _layer("mlp.down_proj.weight", (E, F), "linear"),
    )


_LAYER = _layer_template()
_EMBED = TensorSpec(
    f"{KEY_PREFIX}embed_tokens.weight", (V, E), TE_GROUP, "embedding", defines=("V", "E")
)
_NORM = TensorSpec(f"{KEY_PREFIX}norm.weight", (E,), TE_GROUP, "norm")


@dataclass(frozen=True, eq=False)
class TextEncoderProfile:
    """What the text encoder looks like, and the LoRA targets it has.

    Compared and hashed by identity, like `ArchProfile`: `build_text_encoder_profile` returns one
    shared object per spec.
    """

    spec: TextEncoderSpec
    tensors: Mapping[str, TensorSpec]  # canonical key (with `model.`) -> spec
    size_names: Mapping[str, str]
    lora_targets: Mapping[str, LoraTarget]  # module path -> target
    lora_by_kohya: Mapping[str, LoraTarget]  # kohya name -> target

    @property
    def label(self) -> str:
        return self.spec.label


def text_encoder_matches(
    shapes: Mapping[str, tuple[int, ...]], profile: TextEncoderProfile | None = None
) -> bool:
    """True when `shapes` (file key -> shape) is exactly the layout of the text encoder.

    The key set must equal the profile's, every rank must be the layout's, the named sizes
    (E, Q, K...) are read from the file and must all be at least 1, and every shape must follow
    from them. Dtypes and values are not looked at.
    """
    layout = build_text_encoder_profile() if profile is None else profile
    if shapes.keys() != layout.tensors.keys():
        return False
    if any(len(shapes[key]) != len(spec.shape) for key, spec in layout.tensors.items()):
        return False
    sizes: dict[str, int] = {}
    for key, spec in layout.tensors.items():
        # `defines` may be shorter than the shape: most specs define no size at all.
        for symbol, size in zip(spec.defines, shapes[key], strict=False):
            if symbol is not None:
                sizes.setdefault(symbol, size)
    if any(size < 1 for size in sizes.values()):
        return False
    return all(spec.expected_shape(sizes) == shapes[key] for key, spec in layout.tensors.items())


@cache
def build_text_encoder_profile(spec: TextEncoderSpec = QWEN3_0_6B) -> TextEncoderProfile:
    """The profile of a text encoder (cached: immutable)."""
    specs = [_EMBED]
    for index in range(spec.layers):
        specs += [t.at(index, main_block=False) for t in _LAYER]
    specs.append(_NORM)
    tensors = MappingProxyType({t.path: t for t in specs})
    targets, by_kohya = build_lora_targets(tensors, part="text_encoder", omit=KEY_PREFIX)
    return TextEncoderProfile(spec, tensors, TE_SIZE_NAMES, targets, by_kohya)
