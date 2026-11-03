"""Convert a LoRA between the kohya and the PEFT format, in effect and (mostly) in bytes.

The two formats name the same tensors differently (`lora_unet_<name>.lora_down.weight` against
`diffusion_model.<module path>.lora_A.weight`; `lora_up` against `lora_B`) and treat the scale
differently: a kohya file stores `alpha` next to each module and every loader applies
`alpha / rank` (without an alpha tensor the scale is 1); the PEFT files this app reads have no
alpha. All names come from `core/arch/lora_names.py` (through the parsed modules) and from the
suffix tables of `keys.py`.

PEFT to kohya renames only: every tensor is copied byte for byte and no alpha tensor is added
(no alpha means scale 1, as in the PEFT file). A PEFT file that does have an `.alpha` keeps it,
renamed, byte for byte. The metadata is not touched.

kohya to PEFT bakes the scale into the up matrix: `up * (alpha / rank)`, and no alpha tensor is
written, so the effect is the same with every loader. A module with no alpha tensor, or with a
scale of exactly 1, copies `up` byte for byte; otherwise `up` is read as float32, multiplied and
encoded back in the dtype it had (the overflow rule of `core.precision`: a value that would
become infinite is an error naming the tensor). `down` is always copied byte for byte. An alpha of
0 gives a zero up matrix, which has the same (null) effect. `ss_network_alpha` of the metadata is
removed when baking happened, because it would say something false (the scale is now 1 everywhere).
The sd-scripts hashes in the metadata are removed when they stop being true (see `_metadata`);
`ss_network_dim` and the other entries are left as they are.
A text encoder part (`lora_te_*`) is refused: the PEFT files this app reads have no such part, so
dropping it would silently change the effect.

Tensors are written in the order of the data of the source file and keep their dtype. So, for a
PEFT file WITHOUT `.alpha` tensors, PEFT -> kohya -> PEFT gives the same names, order, dtypes,
tensor bytes and metadata (the sd-scripts hash `sshs_legacy_hash`, if the metadata has one, is the
exception: it covers the header, which a rename changes, so it is removed). A PEFT file WITH
`.alpha` tensors keeps them going to kohya, but coming back they are baked into the up matrices
and dropped: the effect is the same, the tensors are not. The FILE
bytes are the same too only when the source header was written the way `core.io_write` writes it
(compact JSON, padded to 8 bytes): a file made by another tool may format its header differently,
and then only the header bytes differ. kohya -> PEFT -> kohya is equal in effect, not in bytes
(the alpha tensors are gone, and the baked values were rounded to the stored dtype).

Copying byte for byte goes through `TensorReader.read_raw`, which refuses NaN and infinity in a
weight dtype, so a damaged tensor is not copied either (a full check of a file is
`core/safety.py`, step M1.5). This module needs torch (through
`core.precision`), so `core.lora_format.__init__` does not import it.
"""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from anima_merger.core.arch import PEFT_DIT_PREFIX
from anima_merger.core.io import SafetensorsHeader, TensorInfo
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.io_write import PlannedTensor, write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_format.alpha import ALPHA_METADATA_KEY
from anima_merger.core.lora_format.errors import LoraNotConvertible
from anima_merger.core.lora_format.identify import IdentifiedLora, identify_lora
from anima_merger.core.lora_format.keys import KOHYA_SUFFIXES, PEFT_SUFFIXES
from anima_merger.core.lora_format.model import LoraFileFormat, LoraModule, ParsedLora
from anima_merger.core.messages import message
from anima_merger.core.precision import (
    DATA_HASH_KEYS,
    LEGACY_HASH_KEY,
    LossTally,
    Precision,
    encode_tensor,
    without_hashes,
)

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

_KOHYA_BY_ROLE = {role: suffix for suffix, role in KOHYA_SUFFIXES.items()}
_PEFT_BY_ROLE = {role: suffix for suffix, role in PEFT_SUFFIXES.items()}
# Dtypes a baked up matrix can be written back in.
_BAKE_PRECISION = {
    precision.dtype_name: precision
    for precision in (Precision.FP32, Precision.BF16, Precision.FP16)
}


@dataclass(frozen=True)
class LoraConversionResult:
    """The file written, and what the user has to be told about the conversion."""

    path: Path
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _Plan:
    """What to do with the tensors of the source: new names, what to drop, what to multiply."""

    names: Mapping[str, str]  # source key -> key in the output (dropped keys are absent)
    scales: Mapping[str, float]  # source key of an up matrix -> factor to bake into it
    data_changed: bool  # a tensor was multiplied or dropped: the data bytes are not the source's


def convert_lora_format(
    header: SafetensorsHeader,
    dest: str | Path,
    target_format: LoraFileFormat,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraConversionResult:
    """Write the LoRA of `header` to the new file `dest` in `target_format`.

    The LoRA is identified with `identify_lora`; anything else, a LoRA that is already in the
    target format, a text encoder part going to PEFT and an up matrix that cannot be baked in its
    dtype raise LoraNotConvertible (before anything is written). A baked value that overflows
    raises PrecisionOverflow. `protected` and the source itself cannot be the destination;
    `progress`, `cancel` and the errors of the writer and of the reader are those of
    `core.io_write.write_safetensors`. Nothing is left behind on failure.
    """
    parsed = _identified(header).parsed
    _check_convertible(header.path, parsed, target_format)
    plan = _plan(header, parsed, target_format)
    infos = sorted(
        (info for info in header.tensors.values() if info.name in plan.names),
        key=lambda info: info.data_offsets,
    )
    planned = [PlannedTensor(plan.names[i.name], i.dtype, i.shape) for i in infos]
    tally = LossTally()
    written = write_safetensors(
        dest,
        planned,
        _tensors(header, infos, plan, tally),
        metadata=_metadata(header, plan),
        protected=[*protected, header.path],
        progress=progress,
        cancel=cancel,
    )
    return LoraConversionResult(written, _warnings(plan, tally))


def _identified(header: SafetensorsHeader) -> IdentifiedLora:
    verdict = identify_lora(header)
    if isinstance(verdict, IdentifiedLora):
        return verdict
    raise LoraNotConvertible(str(verdict.error)) from verdict.error


def _check_convertible(path: Path, parsed: ParsedLora, target: LoraFileFormat) -> None:
    if parsed.file_format == target:
        raise LoraNotConvertible(
            message(
                path,
                f"this LoRA is already in the {target} format",
                "Nothing to convert: choose the other format, or use the file as it is",
            )
        )
    if target == "peft" and parsed.text_encoder_modules:
        raise LoraNotConvertible(
            message(
                path,
                f"this LoRA has a text encoder part ({len(parsed.text_encoder_modules)} modules, "
                "keys starting with lora_te_), and the PEFT files this app reads have no text "
                "encoder part: converting would drop it and silently change what the LoRA does",
                "Keep this LoRA in the kohya format, or train or use a LoRA without a text "
                "encoder part to get a PEFT file",
            )
        )


def _plan(header: SafetensorsHeader, parsed: ParsedLora, target: LoraFileFormat) -> _Plan:
    names: dict[str, str] = {}
    scales: dict[str, float] = {}
    dropped_alpha = False
    for module in parsed.modules:
        if target == "kohya":
            names.update(_kohya_names(module))
        else:
            names.update(_peft_names(module))
            dropped_alpha = dropped_alpha or module.alpha_key is not None
            if module.scale != 1.0:
                _check_bakeable(header, module)
                scales[module.up_key] = module.scale
    return _Plan(names, scales, dropped_alpha or bool(scales))


def _kohya_names(module: LoraModule) -> dict[str, str]:
    base = module.target.kohya_name
    names = {
        module.down_key: f"{base}.{_KOHYA_BY_ROLE['down']}",
        module.up_key: f"{base}.{_KOHYA_BY_ROLE['up']}",
    }
    if module.alpha_key is not None:
        names[module.alpha_key] = f"{base}.{_KOHYA_BY_ROLE['alpha']}"
    return names


def _peft_names(module: LoraModule) -> dict[str, str]:
    """The PEFT keys of a module; its alpha tensor, if any, is baked in and not carried over."""
    base = f"{PEFT_DIT_PREFIX}{module.target.module}"
    return {
        module.down_key: f"{base}{_PEFT_BY_ROLE['down']}",
        module.up_key: f"{base}{_PEFT_BY_ROLE['up']}",
    }


def _check_bakeable(header: SafetensorsHeader, module: LoraModule) -> None:
    dtype = header.tensors[module.up_key].dtype
    if dtype not in _BAKE_PRECISION:
        raise LoraNotConvertible(
            message(
                header.path,
                f"the scale of this LoRA (alpha / rank = {module.scale:g}) has to be multiplied "
                f"into the up matrices, which are stored as {dtype}, and this app only does that "
                "for F32, F16 and BF16",
                "Convert the LoRA to fp32, bf16 or fp16 with the precision conversion first, "
                "then convert its format",
            )
        )


def _metadata(header: SafetensorsHeader, plan: _Plan) -> dict[str, str]:
    """The metadata of the output: the names changed, so the legacy hash (it covers the header)
    is false; the hashes of the data are false only when the data changed; the metadata alpha
    is false once the scale is baked."""
    stale = [LEGACY_HASH_KEY]
    if plan.data_changed:
        stale.extend(DATA_HASH_KEYS)
    if plan.scales:
        stale.append(ALPHA_METADATA_KEY)
    return without_hashes(header.metadata, stale)


def _tensors(
    header: SafetensorsHeader, infos: list[TensorInfo], plan: _Plan, tally: LossTally
) -> Iterator[tuple[str, "ReadableBuffer"]]:
    """The tensors in file order under their new names; opens the source while it runs."""
    with open_tensors(header) as reader:
        for info in infos:
            scale = plan.scales.get(info.name)
            if scale is None:
                yield plan.names[info.name], reader.read_raw(info.name)
            else:
                yield plan.names[info.name], _baked(reader, header.path, info, scale, tally)


def _baked(
    reader: TensorReader, path: Path, info: TensorInfo, scale: float, tally: LossTally
) -> "ReadableBuffer":
    """`info` multiplied by `scale` in float32 and encoded back in its own dtype."""
    values = reader.read(info.name)
    values.mul_(scale)
    encoded = encode_tensor(values, _BAKE_PRECISION[info.dtype], path=path, name=info.name)
    tally.add(encoded)
    return encoded.data


def _warnings(plan: _Plan, tally: LossTally) -> tuple[str, ...]:
    if not plan.scales:
        return ()
    text = (
        f"The scale alpha / rank was multiplied into the up matrices of {len(plan.scales)} "
        "modules and the alpha tensors were removed (and ss_network_alpha, if the metadata had "
        "it), so the LoRA has the same effect in every loader. Converting it back to kohya gives "
        "the same effect but not the same bytes"
    )
    if tally.zeroed:
        text += (
            f". {tally.zeroed} of {tally.nonzero} non-zero values of the up matrices were too "
            "small for their dtype after the multiplication and were rounded to zero"
        )
    return (text,)
