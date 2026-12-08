"""The History entry of one run, built from what the run noted (`core.run_notes`).

The sources are the `.safetensors` files the arguments name. Their SHA-256 comes from the recipe
the app stored in the files it wrote, matched by file name: nothing is hashed again, so recording
costs no time. A source without a recipe (a failed or cancelled run, a preview, an analysis) has
no hash, only its full path; so has a source whose name is not enough to tell it apart (two
sources with the same name in different folders, or two different hashes for one name): a wrong
hash would be worse than none.

Texts that come from the command line or the file system are made storable here: a byte that is
not UTF-8 is shown as `\\xNN`, a text too long is cut. A written path that cannot be stored as it
is (control or invisible characters) is left out and counted.
"""

import json
import math
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import escape_surrogates, is_plain
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_any_recipe
from anima_merger.history.model import (
    MAX_ARG_CHARS,
    MAX_ARGS,
    MAX_DURATION_S,
    MAX_ERROR_CHARS,
    MAX_OUTPUTS,
    MAX_SOURCES,
    MAX_VERSION_CHARS,
    HistoryEntry,
    HistoryFile,
    HistorySource,
    outcome_of,
)
from anima_merger.runtime.data_dir import MAX_PATH_CHARS

MODEL_SUFFIX: Final = ".safetensors"
_ELLIPSIS: Final = "..."
_MAX_EXIT_CODE: Final = 255


@dataclass(frozen=True)
class RunFacts:
    """What is known of a run when it ends. `candidates` are full paths of possible sources."""

    command: str
    args: tuple[str, ...]
    cwd: Path
    started: datetime
    duration_s: float
    exit_code: int
    written: tuple[Path, ...]
    written_dropped: int
    errors: tuple[str, ...]
    candidates: tuple[Path, ...]
    app_version: str


def _storable(text: str, limit: int) -> str:
    """`text` with lone surrogates escaped, NUL made visible and cut to `limit` characters."""
    text = escape_surrogates(text).replace("\x00", "\\x00")
    if len(text) <= limit:
        return text
    return text[: limit - len(_ELLIPSIS)] + _ELLIPSIS


def storable_path(path: Path) -> bool:
    """Whether `path` can be stored in the journal: absolute, not too long, plain characters."""
    text = str(path)
    return 1 <= len(text) <= MAX_PATH_CHARS and is_plain(text) and path.is_absolute()


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:  # gone or unreadable since it was written: the entry says "not known"
        return None


def _outputs(facts: RunFacts) -> tuple[tuple[HistoryFile, ...], int]:
    kept = [path for path in facts.written if storable_path(path)][:MAX_OUTPUTS]
    dropped = facts.written_dropped + len(facts.written) - len(kept)
    return tuple(HistoryFile(path=path, size=_size(path)) for path in kept), dropped


def _sources(
    facts: RunFacts, written: Iterable[Path], hashes: Mapping[str, str]
) -> tuple[HistorySource, ...]:
    outputs = set(written)
    paths = [p for p in facts.candidates if p not in outputs and storable_path(p)]
    names = Counter(path.name for path in paths)
    return tuple(
        HistorySource(path=path, sha256=hashes.get(path.name) if names[path.name] == 1 else None)
        for path in paths[:MAX_SOURCES]
    )


def _duration(seconds: float) -> float:
    if not math.isfinite(seconds):
        return 0.0
    return min(max(seconds, 0.0), MAX_DURATION_S)


def build_entry(facts: RunFacts, *, entry_id: str, hashes: Mapping[str, str]) -> HistoryEntry:
    """The entry of the run; `hashes` maps a source file name to its SHA-256 (`recipe_hashes`).
    ValidationError when a value still cannot be stored (the caller warns, the run is not
    affected)."""
    outputs, dropped = _outputs(facts)
    args = tuple(_storable(arg, MAX_ARG_CHARS) for arg in facts.args[:MAX_ARGS])
    error = _storable(facts.errors[-1], MAX_ERROR_CHARS) if facts.errors else None
    exit_code = min(max(facts.exit_code, 0), _MAX_EXIT_CODE)
    return HistoryEntry(
        id=entry_id,
        command=facts.command,
        args=args,
        cwd=facts.cwd,
        started=facts.started,
        duration_s=_duration(facts.duration_s),
        outcome=outcome_of(exit_code),
        exit_code=exit_code,
        error=error,
        outputs=outputs,
        outputs_dropped=dropped,
        sources=_sources(facts, (f.path for f in outputs), hashes),
        app_version=_storable(facts.app_version, MAX_VERSION_CHARS),
    )


def _flat_values(values: Iterable[object]) -> Iterable[object]:
    for value in values:
        if isinstance(value, list | tuple):
            yield from value
        else:
            yield value


def source_candidates(values: Iterable[object], cwd: Path) -> tuple[Path, ...]:
    """The existing `.safetensors` files named by `values` (texts, paths, or lists of them, as
    the parsed arguments hold them), as full paths from `cwd`, each once, in order."""
    found: dict[Path, None] = {}
    for value in _flat_values(values):
        if not isinstance(value, str | Path):
            continue
        path = Path(os.path.normpath(cwd / value))
        if path.suffix.lower() == MODEL_SUFFIX and path.is_file():
            found[path] = None
    return tuple(found)


def _named_hashes(data: Any) -> Iterator[tuple[str, str]]:
    """Every `file_name`, `sha256` pair in the parts of a recipe that name a file."""
    if isinstance(data, Mapping):
        name, digest = data.get("file_name"), data.get("sha256")
        if isinstance(name, str) and isinstance(digest, str):
            yield name, digest
        for value in data.values():
            yield from _named_hashes(value)
    elif isinstance(data, list | tuple):
        for value in data:
            yield from _named_hashes(value)


def hashes_by_name(recipes: Iterable[Any]) -> dict[str, str]:
    """File name -> SHA-256 from the recipes (as JSON data); a name that comes with two
    different hashes is left out, since the name alone cannot say which file is which."""
    digests: dict[str, set[str]] = {}
    for recipe in recipes:
        for name, digest in _named_hashes(recipe):
            digests.setdefault(name, set()).add(digest)
    return {name: next(iter(found)) for name, found in digests.items() if len(found) == 1}


def recipe_hashes(outputs: Iterable[Path]) -> dict[str, str]:
    """File name -> SHA-256 of the sources named in the recipes of the `.safetensors` outputs.

    Only a help for the History: a file that cannot be read now, or has no recipe or a damaged
    one, gives no hash (its sources are still listed, by path).
    """
    return hashes_by_name(_recipe_data(outputs))


def _recipe_data(outputs: Iterable[Path]) -> Iterator[Any]:
    for path in outputs:
        if path.suffix.lower() != MODEL_SUFFIX:
            continue
        try:
            recipe = read_any_recipe(read_header(path))
        except (AnimaMergerError, OSError):
            continue
        if recipe is not None:
            yield json.loads(recipe.to_json())
