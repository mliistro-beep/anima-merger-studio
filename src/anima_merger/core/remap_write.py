"""Copy a safetensors file under new tensor names: bytes, dtypes and order stay the source's.

The one writer of the operations that only rename (a LoRA moved to a larger generation, a
checkpoint given the other prefix). Every tensor is read with `read_raw`, one at a time, and
handed to `core.io_write.write_safetensors`, so memory stays at about one tensor and the reader's
check for NaN and infinity in weight dtypes applies. Tensors are written in the order of their
data in the source. Needs torch (through `core.io_tensor_data`).
"""

from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from anima_merger.core.io import SafetensorsHeader, TensorInfo, short_text
from anima_merger.core.io_tensor_data import open_tensors
from anima_merger.core.io_write import PlannedTensor, write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.messages import message
from anima_merger.core.remap_errors import KeyCollision, RemapError

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer


def write_renamed(
    header: SafetensorsHeader,
    names: Mapping[str, str],
    dest: str | Path,
    *,
    metadata: Mapping[str, str],
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Path:
    """Write the tensors of `header` to the new file `dest`, each under `names[source key]`.

    `names` must give every tensor of the file one name, and no two the same one (RemapError,
    KeyCollision; nothing is written). `metadata` is written as given. `protected` and the
    source itself can not be the destination; `progress`, `cancel` and the errors of the writer
    and of the reader are those of `core.io_write.write_safetensors`. Nothing is left behind on
    failure.
    """
    _check_names(header, names)
    infos = sorted(header.tensors.values(), key=lambda info: info.data_offsets)
    planned = [PlannedTensor(names[info.name], info.dtype, info.shape) for info in infos]
    return write_safetensors(
        dest,
        planned,
        _tensors(header, infos, names),
        metadata=metadata,
        protected=[*protected, header.path],
        progress=progress,
        cancel=cancel,
    )


def _check_names(header: SafetensorsHeader, names: Mapping[str, str]) -> None:
    missing = [key for key in header.tensors if key not in names]
    if missing:
        raise RemapError(
            message(
                header.path,
                f"tensor {short_text(missing[0])} has no new name, and writing the file without "
                "it would drop it silently",
                "This is a bug of the app: report it with the file that caused it",
            )
        )
    seen: dict[str, str] = {}
    for key in header.tensors:
        name = names[key]
        if name in seen:
            raise KeyCollision(
                message(
                    header.path,
                    f"tensors {short_text(seen[name])} and {short_text(key)} would both be "
                    f"called {short_text(name)} in the new file, and one would overwrite the "
                    "other",
                    "Nothing was written. This is a bug of the app: report it with the file "
                    "that caused it",
                )
            )
        seen[name] = key


def _tensors(
    header: SafetensorsHeader, infos: list[TensorInfo], names: Mapping[str, str]
) -> Iterator[tuple[str, "ReadableBuffer"]]:
    """The tensors in file order under their new names; opens the source while it runs."""
    with open_tensors(header) as reader:
        for info in infos:
            yield names[info.name], reader.read_raw(info.name)
