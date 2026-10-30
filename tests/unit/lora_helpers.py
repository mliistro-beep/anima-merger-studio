"""Helpers of the LoRA format tests: tiny LoRA files, optionally altered key by key."""

from collections.abc import Callable, Mapping
from pathlib import Path

from anima_merger.core.io import SafetensorsHeader, read_header
from tests.st_files import write_safetensors
from tests.synthetic import encode_scalar, lora_layout

Shapes = dict[str, tuple[int, ...]]
FILE_NAME = "lora.safetensors"
ALPHA_STEPS = 100  # distinct alpha values per file; all are exact in BF16 (integers up to 100)


def alpha_value(index: int) -> float:
    """The alpha written for the `index`-th alpha tensor of a file by `header_from`: 1 to 100."""
    return float(1 + index % ALPHA_STEPS)


def lora_shapes(blocks: int = 28, **kwargs: object) -> Shapes:
    """A mutable copy of a tiny LoRA layout (keyword arguments of `lora_layout`)."""
    return dict(lora_layout(blocks, **kwargs))  # type: ignore[arg-type]


def header_from(
    path: Path,
    shapes: Mapping[str, tuple[int, ...]],
    metadata: Mapping[str, str] | None = None,
) -> SafetensorsHeader:
    """Write BF16 tensors and read the header back.

    Weights are zero-filled. Every scalar alpha tensor (key ending in `.alpha`, shape ()) holds a
    real, non-zero value, `alpha_value(n)` for the n-th one in key order, so that tests of the
    alpha see distinct values. An alpha of another shape stays zero-filled.
    """
    alphas = [k for k, shape in shapes.items() if k.endswith(".alpha") and shape == ()]
    data = {key: encode_scalar("BF16", alpha_value(n)) for n, key in enumerate(alphas)}
    write_safetensors(
        path, {key: ("BF16", shape) for key, shape in shapes.items()}, metadata, data=data
    )
    return read_header(path)


def altered(
    tmp_path: Path,
    alter: Callable[[Shapes], None],
    *,
    blocks: int = 28,
    metadata: Mapping[str, str] | None = None,
    **kwargs: object,
) -> SafetensorsHeader:
    """Header of a tiny LoRA whose layout `alter` changed in place."""
    shapes = lora_shapes(blocks, **kwargs)
    alter(shapes)
    return header_from(tmp_path / FILE_NAME, shapes, metadata)
