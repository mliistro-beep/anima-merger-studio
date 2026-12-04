"""What one LoRA file says about itself, for the Library: `read_file_facts`.

The header is read and analysed without the weights (`analyze_lora(read_weights=False)`: only
the small alpha tensors are read, so the alphas are measured, not declared). The size and the
modification time are taken before the header is read, so a file that changes meanwhile is read
again at the next scan. A file that cannot be read as a LoRA (damaged, a checkpoint, unreadable)
is kept with its problem, so that the user sees it and its folder still lists it. A file that
carries a recipe or a stamp of this app (keys `anima_merger.*`) is an entry of its own, named
after its file: a remapped or resized copy is not one more epoch of its source.

Reliability: the shape facts (format, ranks, alphas, text encoder part) are certain; the
generation is "given" or read from this app's stamp, else a guess (the smallest generation that
holds the blocks); the training run, the epoch, the tags, the trigger words and the settings are
what the training tool declared (probable).
"""

import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.compat_epochs_meta import read_epoch_meta, split_epoch_suffix
from anima_merger.core.compat_prompt import triggers_of
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import escape_for_record
from anima_merger.core.io import read_header
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_types import LoraAnalysis
from anima_merger.core.lora_setting import Setting, read_setting
from anima_merger.core.lora_tags import TagsInfo
from anima_merger.core.lora_training_info import OWN_PREFIX, TrainingInfo
from anima_merger.library.model import (
    MAX_SETTINGS,
    MAX_TEXT_CHARS,
    MAX_TOP_TAGS,
    MAX_VARIANTS,
    MAX_WORD_CHARS,
    MAX_WORDS,
    DeclaredSetting,
    FileFacts,
    SettingGroup,
    TagEntry,
)

_TITLE_KEY = "modelspec.title"


def _settings(info: TrainingInfo) -> tuple[DeclaredSetting, ...]:
    groups: list[tuple[SettingGroup, tuple[Setting, ...]]] = [
        ("training", info.training),
        ("dataset", info.dataset.settings),
        ("noise", info.noise),
        ("base_model", info.base_model),
        ("times", tuple(s for s in (info.times.started, info.times.finished) if s is not None)),
        ("tool", info.tool),
    ]
    found = [
        DeclaredSetting(group=group, key=s.key, value=s.value, shortened=s.shortened)
        for group, items in groups
        for s in items
    ]
    if info.dataset.resolution is not None:
        found.append(
            DeclaredSetting(group="dataset", key="resolution", value=info.dataset.resolution)
        )
    return tuple(found[:MAX_SETTINGS])


def _tags(tags: TagsInfo) -> tuple[TagEntry, ...]:
    counts: Counter[str] = Counter()
    for folder in tags.folders:
        for item in folder.tags:
            counts[item.tag] += item.count
    ordered = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return tuple(
        TagEntry(tag=tag, count=count)
        for tag, count in ordered[:MAX_TOP_TAGS]
        if len(tag) <= MAX_TEXT_CHARS
    )


def _images(tags: TagsInfo) -> int | None:
    declared = [f.images for f in tags.folders if f.images is not None and not f.images_estimated]
    return sum(declared) if declared else None


def _words(words: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(word for word in words if 0 < len(word) <= MAX_WORD_CHARS)[:MAX_WORDS]


def _title(metadata: Mapping[str, str]) -> str | None:
    setting = read_setting(metadata, _TITLE_KEY, "display")
    return None if setting is None else setting.value


def _from_analysis(analysis: LoraAnalysis) -> dict[str, object]:
    rows = analysis.modules
    alphas = [row.alpha for row in rows]
    generation = analysis.generation
    return {
        "blocks": None if generation is None else generation.blocks,
        "blocks_how": None if generation is None else generation.how,
        "file_format": analysis.file_format,
        "variants": tuple(analysis.variants[:MAX_VARIANTS]),
        "modules": analysis.anima_modules,
        "rank_min": None if analysis.ranks is None else analysis.ranks.minimum,
        "rank_max": None if analysis.ranks is None else analysis.ranks.maximum,
        "alpha_min": min(alphas) if alphas else None,
        "alpha_max": max(alphas) if alphas else None,
        "text_encoder": any(group.group == "text_encoder" for group in analysis.groups),
        "triggers": _words(triggers_of(analysis.tags)),
        "tags": _tags(analysis.tags),
        "images": _images(analysis.tags),
        "settings": _settings(analysis.training),
    }


def _unreadable(path: Path, size: int, mtime_ns: int, error: BaseException) -> FileFacts:
    stem, suffix = split_epoch_suffix(path.name)
    return FileFacts(
        path=path,
        size=size,
        mtime_ns=mtime_ns,
        run_name=shown_name(stem),
        suffix=suffix,
        problem=escape_for_record(str(error), limit=MAX_TEXT_CHARS),
    )


def read_file_facts(path: Path) -> FileFacts:
    """The facts of the LoRA file at `path` (see the module text); OSError from `stat` only."""
    stat = os.stat(path)
    size, mtime_ns = stat.st_size, stat.st_mtime_ns
    try:
        header = read_header(path)
        analysis = analyze_lora(header, read_weights=False)
    except (AnimaMergerError, OSError) as error:
        return _unreadable(path, size, mtime_ns, error)
    meta = read_epoch_meta(header)
    made_by_app = any(key.startswith(OWN_PREFIX) for key in header.metadata)
    # a file this app made (remapped, resized, merged, fixed) keeps the output name of its
    # source: it is an entry of its own, named after its file, not one more epoch
    run_name = meta.stem if made_by_app else (meta.output_name or meta.stem)
    return FileFacts.model_validate(
        {
            "path": path,
            "size": size,
            "mtime_ns": mtime_ns,
            "run_name": run_name,
            "made_by_app": made_by_app,
            "epoch": meta.epoch,
            "suffix": meta.suffix,
            "steps": meta.steps,
            "title": _title(header.metadata),
            **_from_analysis(analysis),
        }
    )
