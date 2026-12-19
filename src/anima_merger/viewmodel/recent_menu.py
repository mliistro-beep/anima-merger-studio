"""What the Recent menu of a model field lists (no Qt): the files of the kinds the field takes."""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.escape import escape_for_record
from anima_merger.i18n import N_, t
from anima_merger.runtime.recent_files import RecentFiles, RecentKind
from anima_merger.viewmodel.model_summary import Expect

_MAX_NAME_CHARS: Final = 60
_MAX_FOLDER_CHARS: Final = 30
_TITLES: Final[dict[RecentKind, str]] = {"checkpoint": N_("Checkpoints"), "lora": N_("LoRAs")}


@dataclass(frozen=True)
class RecentSection:
    title: str
    paths: tuple[Path, ...]  # newest first


def sections(recent: RecentFiles, expect: Expect) -> tuple[RecentSection, ...]:
    """The files a field that expects `expect` can use, by kind; a kind with none is left out."""
    kinds: tuple[RecentKind, ...] = ("checkpoint", "lora") if expect == "any" else (expect,)
    return tuple(RecentSection(t(_TITLES[k]), recent.of(k)) for k in kinds if recent.of(k))


def entry_label(path: Path) -> str:
    """The name of the file and its folder, for a menu (where `&&` is shown as `&`)."""
    name = escape_for_record(path.name, limit=_MAX_NAME_CHARS)
    folder = escape_for_record(path.parent.name or str(path.parent), limit=_MAX_FOLDER_CHARS)
    return t("{name} (in {folder})", name=name, folder=folder).replace("&", "&&")


def missing_files(paths: Iterable[Path]) -> frozenset[Path]:
    """The paths where there is no file now. It reads the disk, which may be slow."""
    return frozenset(path for path in paths if not os.path.isfile(path))
