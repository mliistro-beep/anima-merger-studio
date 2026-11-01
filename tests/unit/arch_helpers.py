"""Helpers of the arch tests: write a synthetic checkpoint, optionally altered key by key."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

from anima_merger.core.arch import GENERATIONS, GenerationSpec
from anima_merger.core.io import SafetensorsHeader, read_header
from tests.st_files import write_safetensors
from tests.synthetic import PREFIX_BASE, checkpoint_layout

Shapes = dict[str, tuple[int, ...]]

# A table in which the 40 and 52 block rows are recognized but not supported: it keeps the
# UnsupportedGeneration machinery tested now that the module table supports every generation.
NOT_YET: Mapping[int, GenerationSpec] = {
    blocks: replace(spec, supported=spec.blocks == 28) for blocks, spec in GENERATIONS.items()
}


def tiny_shapes(blocks: int = 28, *, prefix: str = PREFIX_BASE, pos: bool | None = None) -> Shapes:
    """A mutable copy of the tiny checkpoint layout, ready to be altered."""
    return dict(checkpoint_layout(blocks, prefix=prefix, pos_embedder=pos))


def write_shapes(
    path: Path, shapes: Mapping[str, tuple[int, ...]], dtypes: Mapping[str, str] | None = None
) -> SafetensorsHeader:
    """Write zero-filled tensors with the given shapes (BF16 unless `dtypes` says otherwise)."""
    kinds = {} if dtypes is None else dtypes
    tensors = {key: (kinds.get(key, "BF16"), shape) for key, shape in shapes.items()}
    write_safetensors(path, tensors)
    return read_header(path)


def header_of(
    path: Path,
    alter: Callable[[Shapes], None] | None = None,
    *,
    blocks: int = 28,
    prefix: str = PREFIX_BASE,
    pos: bool | None = None,
) -> SafetensorsHeader:
    """Header of a tiny checkpoint written to `path` after `alter` changed its shapes in place."""
    shapes = tiny_shapes(blocks, prefix=prefix, pos=pos)
    if alter is not None:
        alter(shapes)
    return write_shapes(path, shapes)


CONNECTOR_KEYS = {
    "anima_v2_connector.semantic_resampler.latents": (6, 4),
    "anima_v2_connector.quality_anchor.layer_mix_logits": (6, 4),
    "anima_v2_connector.quality_anchor.query_norms.0.weight": (1024,),
    "anima_v2_connector.v2_attentions.0.q.weight": (3, 5, 7),
    "anima_v2_connector.v2_query_norms.0.weight": (2,),
    "anima_v2_connector.v2_semantic_norms.0.weight": (2,),
}


def add_connector(shapes: Shapes, prefix: str = PREFIX_BASE) -> None:
    """Add a few fake keys of the Semantic Connector subtree (any shapes: it is opaque)."""
    shapes.update({prefix + key: shape for key, shape in CONNECTOR_KEYS.items()})
