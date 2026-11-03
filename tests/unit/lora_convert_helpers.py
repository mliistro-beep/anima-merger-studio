"""Helpers of the LoRA format conversion tests: effective updates and altered source files."""

import struct
from collections.abc import Callable, Mapping
from pathlib import Path

import torch

from anima_merger.core.io import read_header
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.lora_format.convert import LoraConversionResult, convert_lora_format
from anima_merger.core.lora_format.model import LoraFileFormat
from tests.st_files import write_safetensors
from tests.synthetic import write_lora
from tests.unit.conversion_helpers import reference_tensors, stored

# Relative rounding error of one stored value, per dtype (half a unit in the last place).
UNIT_ROUNDING = {"F32": 2.0**-24, "F16": 2.0**-11, "BF16": 2.0**-8}


def effective_updates(path: Path) -> dict[str, torch.Tensor]:
    """module path -> up @ down * scale, read with the reference library and the rule of the
    app: with an alpha tensor scale = alpha / rank, without one scale = 1."""
    verdict = identify_lora(read_header(path))
    assert isinstance(verdict, IdentifiedLora)
    tensors = reference_tensors(path)
    updates = {}
    for module in verdict.parsed.modules:
        down = tensors[module.down_key].to(torch.float64)
        up = tensors[module.up_key].to(torch.float64)
        scale = 1.0
        if module.alpha_key is not None:
            scale = float(tensors[module.alpha_key].to(torch.float64)) / down.shape[0]
        updates[module.target.module] = (up @ down) * scale
    return updates


def magnitude_bound(path: Path) -> dict[str, torch.Tensor]:
    """module path -> |up| @ |down| * scale: the scale of the rounding error of each update."""
    verdict = identify_lora(read_header(path))
    assert isinstance(verdict, IdentifiedLora)
    tensors = reference_tensors(path)
    bound = {}
    for module in verdict.parsed.modules:
        down = tensors[module.down_key].to(torch.float64).abs()
        up = tensors[module.up_key].to(torch.float64).abs()
        bound[module.target.module] = (up @ down) * module.scale
    return bound


def rewrite(
    source: Path,
    dest: Path,
    change: Callable[
        [str, str, tuple[int, ...], bytes], tuple[str, str, tuple[int, ...], bytes] | None
    ],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Copy a file tensor by tensor, `change(name, dtype, shape, raw)` may alter or drop (None)."""
    kept = {}
    for name, (dtype, shape, raw) in stored(source).items():
        changed = change(name, dtype, shape, raw)
        if changed is not None:
            kept[changed[0]] = (changed[1], changed[2], changed[3])
    header_metadata = dict(read_header(source).metadata) if metadata is None else dict(metadata)
    return write_safetensors(
        dest,
        {name: (dtype, shape) for name, (dtype, shape, _) in kept.items()},
        header_metadata or None,
        data={name: raw for name, (_, _, raw) in kept.items()},
    )


def without_alpha(source: Path, dest: Path) -> Path:
    """The same LoRA with its `.alpha` tensors removed (scale 1 everywhere)."""
    return rewrite(source, dest, lambda n, d, s, r: None if n.endswith(".alpha") else (n, d, s, r))


def with_alpha(source: Path, dest: Path, alpha: float) -> Path:
    """A PEFT file with a `.alpha` tensor (F32) added after every lora_B weight."""
    tensors = stored(source)
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for name, (dtype, shape, raw) in tensors.items():
        out[name] = (dtype, shape)
        data[name] = raw
        if name.endswith(".lora_B.weight"):
            alpha_name = name.removesuffix(".lora_B.weight") + ".alpha"
            out[alpha_name] = ("F32", ())
            data[alpha_name] = struct.pack("<f", alpha)
    return write_safetensors(dest, out, dict(read_header(source).metadata) or None, data=data)


def poke(path: Path, key: str, position: int, raw: bytes) -> None:
    """Overwrite bytes inside one tensor of an existing file."""
    header = read_header(path)
    info = header.tensors[key]
    with path.open("r+b") as handle:
        handle.seek(8 + header.header_size + info.data_offsets[0] + position)
        handle.write(raw)


def convert(
    source: Path, name: str, target: LoraFileFormat, **options: object
) -> tuple[LoraConversionResult, Path]:
    """Convert `source` to a new file `name` next to it; the source is protected."""
    dest = source.parent / name
    result = convert_lora_format(read_header(source), dest, target, protected=[source], **options)  # type: ignore[arg-type]
    return result, dest


def identified(path: Path) -> IdentifiedLora:
    verdict = identify_lora(read_header(path))
    assert isinstance(verdict, IdentifiedLora), verdict
    return verdict


def kohya_lora(path: Path, **kwargs: object) -> Path:
    """A tiny random 28-block kohya LoRA."""
    return write_lora(path, blocks=28, fmt="kohya", values="random", seed=1, **kwargs)  # type: ignore[arg-type]


def peft_lora(path: Path, **kwargs: object) -> Path:
    """A tiny random 28-block PEFT LoRA."""
    return write_lora(path, blocks=28, fmt="peft", values="random", seed=1, **kwargs)  # type: ignore[arg-type]
