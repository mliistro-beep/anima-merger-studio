"""The part of the `analyze` text for a LoRA that the training tool DECLARED in the metadata:
settings, tags, trigger candidates, and the recipe of this app. Plain strings, no I/O.

None of this is measured on the weights: the label is probabile (a tool can write anything).
Text that comes from the file is already escaped by the core and goes through `safe_text` again.
"""

from anima_merger.cli_analyze_format import plural
from anima_merger.cli_format import percent, safe_text
from anima_merger.core.analyze_types import MetadataSplit
from anima_merger.core.lora_setting import NOT_READABLE, Setting
from anima_merger.core.lora_tags import TagFolder, TagsInfo, TriggerCandidate
from anima_merger.core.lora_training_dataset import DatasetInfo
from anima_merger.core.lora_training_info import TrainingInfo, TrainingTimes

_TOP_TAGS_SHOWN = 10
_CANDIDATES_SHOWN = 10
_SECONDS_PER_MINUTE = 60
_SECONDS_PER_HOUR = 3600
_NO_NAME = "(no name)"


def _folder_name(name: str) -> str:
    return safe_text(name) or _NO_NAME


def _setting(item: Setting) -> str:
    value = NOT_READABLE if item.value is None else safe_text(item.value)
    marked = f"{value} (shortened)" if item.shortened else value
    return f"    {safe_text(item.key)}: {marked}"


def _duration(seconds: float) -> str:
    whole = round(seconds)
    hours, rest = divmod(whole, _SECONDS_PER_HOUR)
    minutes = rest // _SECONDS_PER_MINUTE
    return f"{hours} h {minutes:02d} min ({whole} s)"


def _dataset_lines(dataset: DatasetInfo) -> list[str]:
    lines: list[str] = []
    if dataset.folders_readable is False:
        lines.append("    dataset folders: not readable")
    for folder in dataset.folders:
        facts = []
        if folder.repeats is not None:
            facts.append(plural(folder.repeats, "repeat", "repeats"))
        if folder.images is not None:
            facts.append(plural(folder.images, "image", "images"))
        lines.append(f"    folder {_folder_name(folder.folder)}: {', '.join(facts) or 'no counts'}")
    if dataset.folders_total > len(dataset.folders):
        lines.append(f"    ... and {dataset.folders_total - len(dataset.folders)} more folders")
    lines += [_setting(item) for item in dataset.settings]
    if dataset.resolution is not None:
        lines.append(f"    resolution: {safe_text(dataset.resolution)}")
    return lines


def _time_lines(times: TrainingTimes) -> list[str]:
    lines = [_setting(item) for item in (times.started, times.finished) if item is not None]
    if times.duration_seconds is not None:
        lines.append(f"    duration: {_duration(times.duration_seconds)}")
    return lines


def _groups(training: TrainingInfo) -> list[tuple[str, list[str]]]:
    return [
        ("Training", [_setting(item) for item in training.training]),
        ("Dataset", _dataset_lines(training.dataset)),
        ("Noise and timesteps", [_setting(item) for item in training.noise]),
        ("Base model", [_setting(item) for item in training.base_model]),
        ("Times", _time_lines(training.times)),
        ("Tool", [_setting(item) for item in training.tool]),
    ]


def training_lines(training: TrainingInfo) -> list[str]:
    """The settings declared in the metadata, by group; other keys are only counted."""
    groups = [(title, lines) for title, lines in _groups(training) if lines]
    others = training.other_keys.total
    if not groups and not others:
        return ["Training settings: none declared"]
    lines = [
        "Training settings (declared by the training tool in the metadata, probabile; not "
        "measured on the weights):"
    ]
    for title, group in groups:
        lines += [f"  {title}:", *group]
    if others:
        lines.append(
            f"  Other keys: {others} (only counted: this app does not know them, so it does "
            "not interpret them)"
        )
    return lines


def _images(folder: TagFolder) -> str:
    if folder.images is None:
        return "image count not known"
    count = plural(folder.images, "image", "images")
    if folder.images_estimated:
        return f"about {count} (estimated from the most frequent tag)"
    return count


def _folder_lines(folder: TagFolder) -> list[str]:
    shown = folder.tags[:_TOP_TAGS_SHOWN]
    head = f"  {_folder_name(folder.folder)}: {_images(folder)}"
    if folder.tag_total > len(shown):
        head += f"; top {len(shown)} of {folder.tag_total} tags"
    return [head, *(f"    {safe_text(t.tag)}: {t.count}" for t in shown)]


def tags_lines(tags: TagsInfo) -> list[str]:
    """The most frequent tags of each dataset folder, as declared in the metadata."""
    if tags.state == "absent":
        return ["Tags: none in this file"]
    if tags.state == "unreadable":
        return ["Tags: the file has them, but the text is not readable (probabile, declared)"]
    lines = [
        "Tags (declared by the training tool, probabile): "
        f"{plural(tags.folders_total, 'folder', 'folders')}"
    ]
    for folder in tags.folders:
        lines += _folder_lines(folder)
    if tags.folders_total > len(tags.folders):
        lines.append(f"  ... and {tags.folders_total - len(tags.folders)} more folders")
    return lines


def _candidate_line(candidate: TriggerCandidate) -> str:
    seen = (
        f"'{safe_text(candidate.tag)}' in folder {_folder_name(candidate.folder)}, "
        f"{candidate.count} of {candidate.images} images ({percent(candidate.fraction, 0)})"
    )
    if candidate.kind == "likely_trigger":
        seen = f"likely trigger: {seen}, it matches the {candidate.matched_in}"
    else:
        seen = f"always in the captions: {seen}"
    return f"  {seen}" + (" (image count estimated)" if candidate.images_estimated else "")


def trigger_lines(tags: TagsInfo) -> list[str]:
    """Trigger candidates; empty when the file has no readable tags."""
    if tags.state != "ok":
        return []
    if not tags.candidates:
        return ["Trigger candidates: none found"]
    shown = tags.candidates[:_CANDIDATES_SHOWN]
    lines = [
        "Trigger candidates (probabile: nothing in a file says which word the author meant as "
        "the trigger, and a LoRA can have none):",
        *(_candidate_line(candidate) for candidate in shown),
    ]
    if tags.candidates_total > len(shown):
        lines.append(f"  ... and {tags.candidates_total - len(shown)} more")
    lines.append(
        "  A tag that is in every image can be just a common description like 'photo' or "
        "'1girl', not a trigger"
    )
    return lines


def recipe_lines(metadata: MetadataSplit) -> list[str]:
    """One line for the recipe of this app, pointing to the `recipe` command."""
    lines = []
    if metadata.recipe is not None:
        recipe = metadata.recipe
        sources = ", ".join(f"{label}: {safe_text(name)}" for label, name in recipe.source_labels())
        lines.append(
            f"Recipe of this app: method {recipe.method}; {sources} "
            "(see it all with 'anima-merger recipe FILE')"
        )
    if metadata.recipe_problem is not None:
        lines.append(
            "Recipe of this app that could not be read: "
            f"{safe_text(metadata.recipe_problem)} (see 'anima-merger recipe FILE')"
        )
    return lines
