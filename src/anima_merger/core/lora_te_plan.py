"""Plan the text encoder files of a bake: which LoRAs have one, and where each is written.

A checkpoint holds only the DiT, so a bake leaves the text encoder part of a LoRA (its `lora_te_*`
modules) out. This module decides, from headers alone and without creating anything, what the
files that keep that part would be: one `<LoRA file stem>-te.safetensors` in a folder the user
names. The writing is in `core.lora_te_split` (it needs torch).

The name comes from the file name of the LoRA only (never a path), and is refused when it holds a
control, format, separator or other forbidden character (`core.escape.FORBIDDEN_CATEGORIES`), has
no stem, or would not fit the file system together with the `.partial` file the writer makes
beside it. Names are compared after Unicode normalisation (NFC) and case folding, as a
case-insensitive or normalising disk would: two different LoRAs that give the same name are
refused before anything is written, because one file would silently replace the other, and so is
a name that equals a source or a `protected` file of the same folder (for example the output of
the bake). The same file given twice is one LoRA. A destination that exists is refused (nothing is
ever overwritten), as is one that is a source or a `protected` file.
"""

import os
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.atomic_file import (
    check_destination,
    check_folder_writable,
    check_not_protected,
    check_partial_name_length,
)
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.io_write import SUFFIX
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.messages import message

STAMP_KEY = "anima_merger.text_encoder_part"
NAME_SUFFIX = "-te"


class TeSplitError(AnimaMergerError):
    """The text encoder files cannot be planned or written; the message says what to do."""


class TeUnsafeName(TeSplitError):
    """The name of a LoRA cannot be turned into a safe file name."""


class TeNameCollision(TeSplitError):
    """Two files would be the same file."""


class TeDirectoryError(TeSplitError):
    """The folder for the text encoder files does not exist or is not a folder."""


class TeNotALora(TeSplitError):
    """A file is not an Anima LoRA, so it has no text encoder part to keep."""


@dataclass(frozen=True)
class TePart:
    """The text encoder part of one LoRA and the file it is written to.

    `keys` are the tensors to copy (down, up and alpha of every module) in the order of their
    data in the source file.
    """

    header: SafetensorsHeader
    dest: Path
    keys: tuple[str, ...]
    module_count: int

    @property
    def data_bytes(self) -> int:
        """The bytes of tensor data the file holds (its header is not counted)."""
        infos = (self.header.tensors[key] for key in self.keys)
        return sum(info.data_offsets[1] - info.data_offsets[0] for info in infos)


def name_key(name: str) -> str:
    """The form in which file names are compared: NFC-normalised and case-folded."""
    return unicodedata.normalize("NFC", name).casefold()


def te_file_name(lora: Path) -> str:
    """`<stem>-te.safetensors` for the LoRA file `lora`, or TeUnsafeName."""
    stem = lora.stem
    forbidden = any(unicodedata.category(c) in FORBIDDEN_CATEGORIES for c in lora.name)
    if forbidden or not stem or lora.name.lower() == SUFFIX:
        raise TeUnsafeName(
            message(
                lora,
                "its name cannot be used to name the text encoder file (it is empty or holds "
                "a control or separator character)",
                "Rename the LoRA file with a plain name and try again, or leave --te-dir out",
            )
        )
    return f"{stem}{NAME_SUFFIX}{SUFFIX}"


def _check_directory(directory: Path) -> Path:
    folder = Path(os.path.abspath(directory))
    if not folder.is_dir():
        raise TeDirectoryError(
            message(
                folder,
                "the folder for the text encoder files does not exist or is not a folder",
                "Create the folder first, or give an existing one with --te-dir",
            )
        )
    return folder


def _identified(header: SafetensorsHeader) -> IdentifiedLora:
    verdict = identify_lora(header)
    if not isinstance(verdict, IdentifiedLora):
        raise TeNotALora(
            message(
                header.path,
                f"it is not an Anima LoRA this version can read ({verdict.error})",
                "Give the LoRA files of the bake",
            )
        )
    return verdict


def _check_against(dest: Path, others: Iterable[Path]) -> None:
    """Refuse `dest` when a file of the same folder has the same name in the normalised form."""
    key = name_key(dest.name)
    for other in others:
        same_folder = os.path.abspath(other.parent) == os.path.abspath(dest.parent)
        if same_folder and name_key(other.name) == key:
            raise TeNameCollision(
                message(
                    dest,
                    f"it would be the same file as {short_text(other.name)} (names are compared "
                    "without regard to case or accent form, as some disks do)",
                    "Rename the LoRA file, choose another --te-dir or another --out",
                )
            )


def plan_te_parts(
    headers: Sequence[SafetensorsHeader], directory: Path, *, protected: Iterable[Path]
) -> tuple[TePart, ...]:
    """The files to write in `directory` for the LoRAs of `headers` that have a text encoder part.

    Raises TeDirectoryError, TeNotALora, TeUnsafeName, TeNameCollision, and SafeWriteError for a
    destination that exists, has a name too long for the disk (the `.partial` file included), is a
    source or is in `protected`. Nothing is created.
    """
    folder = _check_directory(directory)
    distinct = list({header.path: header for header in headers}.values())
    guard = [*protected, *(header.path for header in distinct)]
    parts: list[TePart] = []
    owners: dict[str, Path] = {}
    for header in distinct:
        modules = _identified(header).parsed.text_encoder_modules
        if not modules:
            continue
        name = te_file_name(header.path)
        owner = owners.setdefault(name_key(name), header.path)
        if owner != header.path:
            raise TeNameCollision(
                message(
                    header.path,
                    f"it would write {short_text(name)}, the same file as the one of "
                    f"{short_text(owner.name)} from {str(owner.parent)!r}",
                    "Rename one of the two LoRA files, or bake them in separate runs",
                )
            )
        dest = folder / name
        check_not_protected(dest, guard)
        _check_against(dest, guard)
        check_destination(dest, overwrite=False, suffix=SUFFIX)
        check_partial_name_length(dest)
        parts.append(_part(header, dest, len(modules)))
    if parts:
        check_folder_writable(parts[0].dest)
    return tuple(parts)


def _part(header: SafetensorsHeader, dest: Path, module_count: int) -> TePart:
    modules = _identified(header).parsed.text_encoder_modules
    wanted = {
        key for m in modules for key in (m.down_key, m.up_key, m.alpha_key) if key is not None
    }
    infos = sorted((header.tensors[key] for key in wanted), key=lambda info: info.data_offsets)
    return TePart(header, dest, tuple(info.name for info in infos), module_count)
