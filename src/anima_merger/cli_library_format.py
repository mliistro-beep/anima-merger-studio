"""The text of the `library` command. Plain strings, no I/O.

Everything that comes from a file (names, tags, settings) or from the user (notes, tags) goes
through `safe_text`: a crafted name cannot move the cursor or recolor the terminal.
"""

from pathlib import Path

from anima_merger.cli_analyze_format import plural
from anima_merger.cli_format import format_size, safe_text
from anima_merger.core.blockmap.labels import LoraLabels
from anima_merger.library.labels_import import LabelsImport
from anima_merger.library.model import FileFacts, FileRecord, LibraryIndex, RunRecord, UserData
from anima_merger.library.runs import Run, data_in_force, pending_files, pending_runs, trigger_words
from anima_merger.library.scan import ScanOutcome

NO_FOLDERS = (
    "The Library has no folders yet. Add the folder of your LoRA files with "
    "'anima-merger library folders add DIR', then run 'anima-merger library scan'."
)
NO_MATCH = "No training matches."
EMPTY = "The Library lists no LoRA file yet: run 'anima-merger library scan'."
NOTHING_WAITING = "No data of yours is waiting: nothing is waiting for a file that is gone."
NOTHING_TO_CHANGE = "There is nothing to change: name at least one change (see --help)."
SAVED = "Your data are saved."
SCAN_CANCELLED = "Scan stopped; what was read so far is saved."
CANCELLED = "Cancelled; nothing was saved."
IMPORT_CANCELLED = "Import stopped; the types given so far are saved."
FORGET_WHAT = (
    "Name what to forget: either a folder or a file (anima-merger library forget PLACE), or "
    "--all for every waiting record, not both. See them first with "
    "'anima-merger library list --missing'"
)

_HOW = {
    "given": "given (certain)",
    "stamp": "written by this app when it remapped the file (certain)",
    "guess": "the smallest generation that holds its blocks (to verify on Anima)",
}
_GROUP_NAMES = {
    "training": "training",
    "dataset": "dataset",
    "noise": "noise and timesteps",
    "base_model": "base model",
    "times": "times (UTC)",
    "tool": "tool",
}


def _words(items: tuple[str, ...]) -> str:
    return ", ".join(safe_text(item) for item in items)


def _range(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "-"
    return f"{low:g}" if low == high else f"{low:g}-{high:g}"


def folder_lines(folders: tuple[Path, ...]) -> list[str]:
    if not folders:
        return [NO_FOLDERS]
    return ["Folders of the Library:", *(f"  {safe_text(str(folder))}" for folder in folders)]


def _waiting_line(index: LibraryIndex) -> str | None:
    runs, files = len(pending_runs(index)), len(pending_files(index))
    if not runs and not files:
        return None
    return (
        f"{plural(runs, 'training', 'trainings')} and {plural(files, 'file', 'files')} with "
        "your data are waiting for their file: see 'anima-merger library list --missing'."
    )


def state_lines(folders: tuple[Path, ...], index: LibraryIndex, runs: int) -> list[str]:
    lines = folder_lines(folders)
    if folders:
        lines.append(
            f"{plural(runs, 'training', 'trainings')}, "
            f"{plural(len(index.files), 'file', 'files')} in the Library."
        )
    waiting = _waiting_line(index)
    return lines if waiting is None else [*lines, waiting]


def scan_lines(outcome: ScanOutcome, runs: int) -> list[str]:
    lines = [
        f"{plural(outcome.read, 'file read', 'files read')}, {outcome.reused} unchanged; "
        f"{plural(runs, 'training', 'trainings')} in the Library."
    ]
    if outcome.unreadable_files:
        count = plural(outcome.unreadable_files, "file could", "files could")
        lines.append(
            f"{count} not be read as a LoRA: 'anima-merger library list --search NAME' and "
            "'show' say why."
        )
    if outcome.skipped:
        count = plural(len(outcome.skipped), "file skipped", "files skipped")
        lines.append(
            f"{count}: the name has control or invisible characters, so it cannot be kept in the "
            "Library. Rename it with plain characters and scan again:"
        )
        lines += [f"  {safe_text(str(path))}" for path in outcome.skipped]
    if outcome.reattached:
        count = plural(outcome.reattached, "record of your data", "records of your data")
        verb = "followed its file" if outcome.reattached == 1 else "followed their files"
        lines.append(f"{count} {verb} to its new place (found by SHA-256).")
    for folder in outcome.missing_folders:
        lines.append(f"Folder not found (not connected?): {safe_text(str(folder))}")
    for folder in outcome.unreadable_folders:
        lines.append(f"Folder that could not be read (permissions?): {safe_text(str(folder))}")
    runs_waiting, files_waiting = (
        len(pending_runs(outcome.index)),
        len(pending_files(outcome.index)),
    )
    if runs_waiting:
        count = plural(runs_waiting, "training with your data has", "trainings with your data have")
        lines.append(f"{count} no file any more: they wait (see 'list --missing').")
    if files_waiting:
        lines.append(
            f"{plural(files_waiting, 'file with your data is', 'files with your data are')} gone:"
            " the data wait (see 'list --missing')."
        )
    lines += _info_lines(outcome)
    if outcome.pictures is not None:
        lines.append(
            f"{plural(outcome.pictures, 'picture of the LoRAs', 'pictures of the LoRAs')} "
            "(beside the files, training samples, images of this app and of Anima LoRA Studio)."
        )
    if outcome.pictures_stopped:
        lines.append(
            "Looking for pictures was stopped: the files are up to date, the pictures are those "
            "of the last scan. Scan again to look for them."
        )
    if outcome.cancelled:
        lines.append(SCAN_CANCELLED)
    return lines


def _info_lines(outcome: ScanOutcome) -> list[str]:
    """What the scan read from the .civitai.info files other programs leave beside a LoRA."""
    lines = []
    if outcome.civitai_infos:
        count = plural(outcome.civitai_infos, ".civitai.info file", ".civitai.info files")
        lines.append(f"Civitai data read from {count} (no network).")
    if outcome.infos_refused:
        count = plural(len(outcome.infos_refused), ".civitai.info file", ".civitai.info files")
        lines.append(
            f"{count} could not be used (not readable, not an answer of Civitai with the SHA-256 "
            "of the file, about another file, or its LoRA could not be read); the Civitai tab "
            "can look the file up instead:"
        )
        lines += [f"  {safe_text(str(path))}" for path in outcome.infos_refused]
    return lines


def _blocks(facts: FileFacts) -> str:
    return "? blocks" if facts.blocks is None else f"{facts.blocks} blocks"


def run_line(run: Run) -> str:
    shown = run.shown
    words, source = trigger_words(run.data, shown)
    trigger = _words(words) if words else "none"
    origin = "proposed" if source == "file" else "yours"
    kind = run.data.type or "no type"
    parts = [
        safe_text(run.name),
        f"[{kind}]",
        _blocks(shown),
        shown.file_format or ("variant" if shown.variants else "?"),
        plural(len(run.files), "epoch", "epochs"),
        f"triggers: {trigger} ({origin})",
        safe_text(str(run.folder)),
    ]
    if shown.problem is not None:
        parts.insert(1, "[not readable]")
    if shown.made_by_app:
        parts.insert(1, "[made by this app]")
    return "  ".join(parts)


def list_lines(runs: tuple[Run, ...], *, any_files: bool) -> list[str]:
    if not runs:
        return [NO_MATCH if any_files else EMPTY]
    return [run_line(run) for run in runs]


def _choices_line(record: RunRecord) -> str:
    """What a training record without data holds: its chosen epoch, its cover, or both."""
    if record.chosen is not None and record.cover is not None:
        return "(chosen epoch and cover only)"
    if record.cover is not None:
        return "(cover only)"
    return "(chosen epoch only)"


def _data_line(data: UserData, empty: str = "") -> str:
    bits = [
        f"type {data.type}" if data.type else "",
        f"triggers {_words(data.triggers)}" if data.triggers else "",
        f"tags {_words(data.tags)}" if data.tags else "",
        f"note {safe_text(data.note)!r}" if data.note else "",
    ]
    return "; ".join(bit for bit in bits if bit) or empty


def _pending_run(record: RunRecord) -> str:
    where = safe_text(str(record.folder))
    data = _data_line(record.data, _choices_line(record))
    return f"  training {safe_text(record.name)} in {where}: {data}"


def _pending_file(record: FileRecord) -> str:
    return f"  file {safe_text(str(record.path))}: {_data_line(record.data)}"


def pending_lines(index: LibraryIndex) -> list[str]:
    runs, files = pending_runs(index), pending_files(index)
    if not runs and not files:
        return [NOTHING_WAITING]
    return [
        "Your data waiting for a file that is gone (a scan finds moved files by their content):",
        *(_pending_run(record) for record in runs),
        *(_pending_file(record) for record in files),
        "Forget them with 'anima-merger library forget PLACE' (or --all).",
    ]


def _epoch_line(run: Run, facts: FileFacts, selected: FileFacts) -> str:
    marks = [
        "shown" if facts == run.shown else "",
        "chosen" if facts == run.chosen else "",
        "this file" if facts == selected else "",
    ]
    epoch = "" if facts.epoch is None else f"epoch {facts.epoch}"
    tags = ", ".join(mark for mark in marks if mark)
    text = f"    {safe_text(facts.name)}  {epoch}  {format_size(facts.size)}"
    return f"{text}  [{tags}]" if tags else text


def _user_lines(run: Run, record: FileRecord | None, facts: FileFacts) -> list[str]:
    data = data_in_force(run.data, None if record is None else record.data)
    own = UserData() if record is None else record.data

    def origin(field_set: bool) -> str:
        return "this file only" if field_set else "yours"

    words, source = trigger_words(data, facts)
    if source == "file":
        trigger = f"{_words(words) or 'none'} (proposed from the captions and the names: probable)"
    else:
        trigger = f"{_words(words) or 'none'} ({origin(own.triggers is not None)})"
    lines = [
        f"  Type: {data.type} ({origin(own.type is not None)})"
        if data.type
        else "  Type: not chosen",
        f"  Trigger words: {trigger}",
    ]
    if data.tags:
        lines.append(f"  Tags: {_words(data.tags)} ({origin(bool(own.tags))})")
    if data.note:
        lines.append(f"  Note: {safe_text(data.note)} ({origin(bool(own.note))})")
    return lines


def _shape_lines(facts: FileFacts) -> list[str]:
    how = "" if facts.blocks_how is None else f", {_HOW[facts.blocks_how]}"
    lines = [f"  Generation: {_blocks(facts)}{how}"]
    if facts.variants:
        lines.append(f"  Kind: {_words(facts.variants)} (certain)")
    lines.append(
        f"  Format: {facts.file_format or '?'}, rank {_range(facts.rank_min, facts.rank_max)}, "
        f"alpha {_range(facts.alpha_min, facts.alpha_max)}, {facts.modules} modules, "
        f"text encoder part: {'yes' if facts.text_encoder else 'no'} (certain)"
    )
    return lines


def _dataset_lines(facts: FileFacts) -> list[str]:
    lines = []
    if facts.images is not None:
        lines.append(f"  Images of the dataset: {facts.images} (declared: probable)")
    if facts.tags:
        shown = ", ".join(f"{safe_text(t.tag)} {t.count}" for t in facts.tags[:15])
        lines.append(f"  Most frequent tags of the captions: {shown}")
    return lines


def _settings_lines(facts: FileFacts) -> list[str]:
    if not facts.settings:
        return []
    lines = ["  Settings declared by the training tool (probable):"]
    group = None
    for item in facts.settings:
        if item.group != group:
            group = item.group
            lines.append(f"    {_GROUP_NAMES[group]}:")
        value = "not readable" if item.value is None else safe_text(item.value)
        cut = " (shortened)" if item.shortened else ""
        lines.append(f"      {safe_text(item.key)}: {value}{cut}")
    return lines


def show_lines(run: Run, facts: FileFacts, record: FileRecord | None) -> list[str]:
    lines = [
        f"Training: {safe_text(run.name)} (folder {safe_text(str(run.folder))})",
        *_user_lines(run, record, facts),
        f"  Epochs ({len(run.files)}):",
        *(_epoch_line(run, item, facts) for item in run.files),
        f"File: {safe_text(str(facts.path))}",
    ]
    if facts.problem is not None:
        return [*lines, f"  Not readable as a LoRA: {safe_text(facts.problem)}"]
    if facts.made_by_app:
        lines.append(
            "  Made by this app (remap, resize, merge or fix): its stamp or recipe is in the "
            "file (certain)"
        )
    if facts.title is not None:
        lines.append(f"  Real name: {safe_text(facts.title)} (modelspec.title: probable)")
    lines += _shape_lines(facts) + _dataset_lines(facts) + _settings_lines(facts)
    if facts.sha256 is not None:
        lines.append(f"  SHA-256: {facts.sha256}")
    return lines


def forget_line(count: int) -> str:
    return f"{count} forgotten (records of your data waiting for a file that is gone)."


def folder_added_line(folder: Path) -> str:
    return (
        f"Added to the Library: {safe_text(str(folder))}. Run 'anima-merger library scan' to "
        "read its files."
    )


def folder_removed_line(folder: Path, *, was_there: bool) -> str:
    if not was_there:
        return f"This is not a folder of the Library: {safe_text(str(folder))}"
    return f"Folder removed from the Library: {safe_text(str(folder))} (no file was touched)."


def import_lines(report: LabelsImport, labels: LoraLabels) -> list[str]:
    lines = [
        f"{plural(report.typed, 'training got a type', 'trainings got a type')} from "
        f"{safe_text(str(labels.source))}; {report.kept} kept the type you had chosen."
    ]
    if report.unused_rows:
        count = plural(len(report.unused_rows), "row matched", "rows matched")
        lines.append(f"{count} no training:")
        lines += [f"  {safe_text(str(folder))}" for folder in report.unused_rows]
    if report.cancelled:
        lines.append(IMPORT_CANCELLED)
    return lines
