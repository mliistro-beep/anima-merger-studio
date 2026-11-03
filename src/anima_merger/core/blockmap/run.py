"""block_map_paths: a block map for every 28-block LoRA under the given files and folders.

The inputs are scanned like `inspect_paths` does (same validation and same leftovers). For each
file the header is read and `identify_lora` says what the LoRA is; a LoRA of the 28-block
generation gets its map. A LoRA of a larger generation is skipped on purpose, from the same
verdict. For any other file `inspect_file` (which reads the header once more, only for the files
that are skipped) says what it is, and that becomes the reason it is skipped. A problem with one
file never stops the run; `Cancelled` does.
"""

import os
from collections.abc import Iterable
from pathlib import Path

from anima_merger.core.arch import lora_generation
from anima_merger.core.blockmap.compute import lora_block_map
from anima_merger.core.blockmap.errors import BlockMapError
from anima_merger.core.blockmap.model import LoraBlockMap
from anima_merger.core.blockmap.result import (
    BlockMapResult,
    MapFn,
    SkippedFile,
    SkipReason,
    reason_for_kind,
)
from anima_merger.core.inspect import FileKind, inspect_file
from anima_merger.core.inspect.scan import scan_inputs
from anima_merger.core.io import SafetensorsHeaderError, read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.messages import message

_DAMAGED_ADVICE = "Save or download the file again"
_MEMORY_PROBLEM = (
    "the computation needs more memory than is available, or the file is damaged, and the run "
    "continued with the other files"
)
_MEMORY_ADVICE = (
    "Close other programs and run it again; if it fails again, save or download the file again"
)


def block_map_paths(
    paths: Iterable[str | os.PathLike[str]],
    *,
    recursive: bool = True,
    on_map: MapFn | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> BlockMapResult:
    """Maps in path order, the files that were skipped with a reason, and what the scan left out.

    A bad input path raises InspectPathError before anything is scanned. `on_map(map)` is called
    with each map as soon as it is made, then `progress(done, total)` once per file; `cancel()`
    is asked before each file and between the modules of a file: when it returns True,
    `Cancelled` is raised.
    """
    scan = scan_inputs(paths, recursive=recursive)
    maps: list[LoraBlockMap] = []
    skipped: list[SkippedFile] = []
    for done, path in enumerate(scan.files, start=1):
        if cancel is not None and cancel():
            raise Cancelled
        outcome = _map_file(path, cancel)
        if isinstance(outcome, SkippedFile):
            skipped.append(outcome)
        else:
            maps.append(outcome)
            if on_map is not None:
                on_map(outcome)
        if progress is not None:
            progress(done, len(scan.files))
    return BlockMapResult(
        maps=tuple(maps),
        skipped=tuple(skipped),
        skipped_links=scan.skipped_links,
        ignored=scan.ignored,
        unreadable_folders=scan.unreadable_folders,
    )


def _map_file(path: Path, cancel: CancelFn | None) -> LoraBlockMap | SkippedFile:
    try:
        header = read_header(path)
    except (SafetensorsHeaderError, OSError):
        return _explain(path)
    verdict = identify_lora(header)
    if not isinstance(verdict, IdentifiedLora):
        return _explain(path)
    if verdict.generation != lora_generation():
        return _larger_lora(header.path, verdict.generation.blocks)
    try:
        return lora_block_map(header, verdict.parsed, cancel=cancel)
    except (SafetensorsHeaderError, BlockMapError, FileChanged, OSError) as error:
        # TensorReadError is a SafetensorsHeaderError: NaN or infinite values, a tensor that
        # is missing or too large, a file that changed or ended early.
        return SkippedFile(path.absolute(), SkipReason.DAMAGED, f"{error}. {_DAMAGED_ADVICE}")
    except (MemoryError, RuntimeError):
        # Only the computation can run out of memory (torch raises RuntimeError for it): a
        # damaged file may ask for matrices the machine cannot hold. Nothing else is caught here.
        return SkippedFile(
            path.absolute(),
            SkipReason.DAMAGED,
            message(path, _MEMORY_PROBLEM, _MEMORY_ADVICE),
        )


def _explain(path: Path) -> SkippedFile:
    """Why the file has no map, from the inspector's verdict."""
    report = inspect_file(path)
    if report.kind is FileKind.LORA and report.lora is not None:
        return _larger_lora(report.path, report.lora.min_blocks)
    reason = reason_for_kind(report.kind)
    text = report.message or _KIND_TEXT.get(report.kind, "this file is not a LoRA for Anima")
    return SkippedFile(report.path, reason, text)


def _larger_lora(path: Path, blocks: int | None) -> SkippedFile:
    """A usable LoRA of another generation than the 28-block one: skipped on purpose."""
    if blocks is None or blocks == lora_generation().blocks:
        # parsed once, then not: the file changed meanwhile (a LoRA with no block modules, size
        # None, is parsed by the 28-block profile too)
        return SkippedFile(path, SkipReason.DAMAGED, _KIND_TEXT[FileKind.LORA])
    text = message(
        path,
        f"this LoRA has at least {blocks} blocks, and the block map only covers 28-block LoRA for "
        "now, because shares over different block counts cannot be compared directly",
        "Use 'anima-merger inspect' on it: inspect recognizes them. Map only 28-block LoRA",
    )
    return SkippedFile(path, SkipReason.UNSUPPORTED_GENERATION, text)


_KIND_TEXT = {
    FileKind.CHECKPOINT: "this is an Anima checkpoint, not a LoRA. Choose a LoRA file",
    FileKind.TEXT_ENCODER: "this is the text encoder, not a LoRA. Choose a LoRA file",
    FileKind.LORA: "the file changed while it was being read. Run the command again",
}
