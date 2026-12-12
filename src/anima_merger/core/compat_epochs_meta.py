"""What the metadata and the name of an epoch file say about the epoch (no tensor data).

kohya writes `ss_epoch` and `ss_steps` (whole numbers as text), `ss_output_name`,
`ss_session_id` and `ss_training_started_at`; its intermediate files are called
`<output_name>-0000NN.safetensors` and the final one has no suffix. All of it is untrusted text
from a file: it is read with the strict readers of `core.lora_setting`, and a value that is not
a plain whole number (a sign, spaces, other scripts, too many digits) or not a short clean text
counts as missing, never as an error.
"""

import re
from dataclasses import dataclass
from typing import Final

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_setting import read_setting

_SUFFIX: Final = re.compile(r"(?P<stem>.*)-(?P<number>[0-9]{6})")
_EXTENSION: Final = ".safetensors"


@dataclass(frozen=True)
class EpochMeta:
    """The epoch facts of one file: `name` is escaped and shortened, `stem` is the file name
    without the extension and without the `-0000NN` suffix (the escaped name too)."""

    name: str
    stem: str
    epoch: int | None
    steps: int | None
    suffix: int | None
    output_name: str | None
    session_id: str | None
    started_at: str | None


def _number(header: SafetensorsHeader, key: str) -> int | None:
    setting = read_setting(header.metadata, key, "int")
    return None if setting is None or setting.value is None else int(setting.value)


def _text(header: SafetensorsHeader, key: str) -> str | None:
    setting = read_setting(header.metadata, key, "text")
    return setting.value or None if setting is not None else None


def split_epoch_suffix(file_name: str) -> tuple[str, int | None]:
    """(the file name without `.safetensors` and without `-0000NN`, that number or None); raw."""
    base = file_name[: -len(_EXTENSION)] if file_name.lower().endswith(_EXTENSION) else file_name
    found = _SUFFIX.fullmatch(base)
    return (found["stem"], int(found["number"])) if found else (base, None)


def read_epoch_meta(header: SafetensorsHeader) -> EpochMeta:
    """The epoch facts of a file, from its header and its name."""
    file_name = header.path.name
    stem, suffix = split_epoch_suffix(file_name)
    return EpochMeta(
        name=shown_name(file_name),
        stem=shown_name(stem),
        epoch=_number(header, "ss_epoch"),
        steps=_number(header, "ss_steps"),
        suffix=suffix,
        output_name=_text(header, "ss_output_name"),
        session_id=_text(header, "ss_session_id"),
        started_at=_text(header, "ss_training_started_at"),
    )
