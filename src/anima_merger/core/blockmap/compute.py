"""lora_block_map: read the tensors of a LoRA once and add up the energy of its modules."""

import math

from anima_merger.core.arch import LoraTarget, lora_generation
from anima_merger.core.blockmap.errors import BlockMapError, InvalidFactors
from anima_merger.core.blockmap.model import CellKey, LoraBlockMap
from anima_merger.core.blockmap.norms import delta_energy
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.lora_format import LoraModule, ParsedLora
from anima_merger.core.messages import message

_EPOCH_KEY = "ss_epoch"
_EPOCH_MAX_DIGITS = 9


def epoch_of(header: SafetensorsHeader) -> int | None:
    """The `ss_epoch` of the metadata as a whole number of 0 or more, else None (never raises)."""
    text = header.metadata.get(_EPOCH_KEY, "").strip()
    if text.isascii() and text.isdigit() and len(text) <= _EPOCH_MAX_DIGITS:
        return int(text)
    return None


def lora_block_map(
    header: SafetensorsHeader,
    parsed: ParsedLora,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraBlockMap:
    """The block map of the LoRA `parsed` (from `parse_lora` on the same `header`).

    The file is opened once and the down and up matrices of one module are in memory at a time.
    `cancel()` is asked before each module (True raises Cancelled) and `progress(done, total)`
    is called after each one, text encoder modules included. A tensor that cannot be read
    raises what open_tensors and TensorReader.read raise (TensorReadError, FileChanged,
    OSError); matrices that do not fit raise InvalidFactors.
    """
    if header.path != parsed.path:
        raise BlockMapError(
            message(
                header.path,
                f"the parsed LoRA belongs to the other file {str(parsed.path)!r}",
                "This is a bug of the program: please report it",
            )
        )
    modules = (*parsed.modules, *parsed.text_encoder_modules)
    ranks = [module.rank for module in modules]
    groups: dict[CellKey, list[float]] = {}
    te_energies: list[float] = []
    with open_tensors(header) as reader:
        for done, module in enumerate(modules, start=1):
            if cancel is not None and cancel():
                raise Cancelled
            energy = _module_energy(reader, module)
            if module.target.part == "text_encoder":
                te_energies.append(energy)
            else:
                groups.setdefault(_cell_key(header, module.target), []).append(energy)
            if progress is not None:
                progress(done, len(modules))
    return LoraBlockMap.from_energies(
        parsed.path,
        parsed.file_format,
        lora_generation().blocks,
        {key: (len(values), math.fsum(values)) for key, values in groups.items()},
        text_encoder_modules=len(te_energies),
        text_encoder_energy=math.fsum(te_energies),
        rank_min=min(ranks),
        rank_max=max(ranks),
        epoch=epoch_of(header),
        dit_rank_max=max((m.rank for m in parsed.modules), default=None),
    )


def _cell_key(header: SafetensorsHeader, target: LoraTarget) -> CellKey:
    if target.block is None:
        return CellKey.of_group(target.group)
    if target.component is None:
        raise BlockMapError(
            message(
                header.path,
                f"the module {short_text(target.module)} is in a block but has no component",
                "This is a bug of the program: please report it",
            )
        )
    return CellKey.main(target.block, target.component)


def _module_energy(reader: TensorReader, module: LoraModule) -> float:
    down = reader.read(module.down_key)
    up = reader.read(module.up_key)
    try:
        return delta_energy(down, up, module.scale)
    except InvalidFactors as error:
        raise InvalidFactors(
            message(
                reader.header.path,
                f"module {short_text(module.target.module)}: {error}",
                "Check that the file is the right one",
            )
        ) from error
