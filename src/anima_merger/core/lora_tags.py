"""The tags a LoRA was trained on, and the words that probably call it (trigger candidates).

`ss_tag_frequency` is parsed with the limits of `core.lora_tag_frequency` (text that does not fit
is "unreadable", never an exception). For each dataset folder the `MAX_TOP_TAGS` most frequent
tags are listed with their counts, ordered by count and then by name, and with the image count of
the folder: the `img_count` that `ss_dataset_dirs` declares, else the largest tag count as an
estimate (flagged, because a tag in every caption would give the true count, no more).

A trigger candidate is a tag in at least `TRIGGER_FRACTION` (95 percent) of the images of a
folder. It is a "likely trigger" when it also appears, case-insensitively and as whole words, in
the `ss_output_name`, in the file name (without extension) or in the folder name; otherwise it is
only "always in the captions" (a tag like "1girl" or "solo" is that too). Names are split into
words on underscores, hyphens, dots and spaces (digits stay in the word); the repeat prefix of a
folder ("10_") and the epoch suffix of a file ("-000010") are dropped; a name word that ends in
digits is also tried without them ("mychar2" matches "mychar"). A tag of several words matches a
run of consecutive words. When the image count is only an estimate (the folder declares none),
every tag looks "always present", so only tags that match a name are candidates, and they are
flagged `images_estimated`.

Bounds against hostile metadata: dataset names and tags over `core.lora_tag_frequency`'s
`MAX_NAME_CHARS` are skipped (and counted); a name or tag over `MAX_MATCH_CHARS` characters or
`MAX_MATCH_WORDS` words is never matched; at most `MAX_CANDIDATES_EXAMINED` tags per folder are
examined (the most frequent), so `candidates_total` counts the examined ones. Probable only:
nothing in a file says which tag the author meant as the trigger, and a LoRA trained without a
trigger word has none. Names and tags come from the file:
they are escaped and shortened before they are shown.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from anima_merger.core.escape import escape_for_record
from anima_merger.core.lora_setting import read_setting
from anima_merger.core.lora_tag_frequency import TAGS_KEY, read_tag_frequency
from anima_merger.core.lora_training_dataset import (
    DIRS_KEY,
    MAX_FOLDER_CHARS,
    parse_dataset_dirs,
)
from anima_merger.core.safety_types import Reliability

MAX_TOP_TAGS: Final = 20
MAX_FOLDERS_SHOWN: Final = 50
MAX_CANDIDATES_SHOWN: Final = 50
MAX_TAG_SHOWN_CHARS: Final = 80
TRIGGER_FRACTION: Final = 0.95
MAX_MATCH_CHARS: Final = 200
MAX_MATCH_WORDS: Final = 20
MAX_CANDIDATES_EXAMINED: Final = 1000

TagsState = Literal["absent", "unreadable", "ok"]
CandidateKind = Literal["likely_trigger", "always_in_captions"]

_WORDS = re.compile(r"[_\-. ]+")
_REPEAT_PREFIX = re.compile(r"^[0-9]+_")  # "10_acl": the repeats of a kohya folder
_EPOCH_SUFFIX = re.compile(r"-[0-9]{6}$")  # "name-000010": the epoch sd-scripts adds
_DIGITS = "0123456789"
_OUTPUT_NAME = "ss_output_name"


@dataclass(frozen=True)
class TagCount:
    tag: str  # escaped and shortened
    count: int


@dataclass(frozen=True)
class TagFolder:
    """The tags of one dataset folder. `images` is None for a folder without tags and without a
    declared count; `images_estimated` says that it is the largest tag count."""

    folder: str
    images: int | None
    images_estimated: bool
    tags: tuple[TagCount, ...]  # the most frequent ones
    tag_total: int  # all the distinct tags of the folder


@dataclass(frozen=True)
class TriggerCandidate:
    tag: str
    folder: str
    count: int
    images: int
    fraction: float
    kind: CandidateKind
    matched_in: str | None  # "output name", "file name" or "folder name" for a likely trigger
    images_estimated: bool = False


@dataclass(frozen=True)
class TagsInfo:
    """The tags of a file. `folders` and `candidates` are bounded; the totals are exact."""

    state: TagsState = "absent"
    folders: tuple[TagFolder, ...] = ()
    folders_total: int = 0
    candidates: tuple[TriggerCandidate, ...] = ()
    candidates_total: int = 0
    skipped_entries: int = 0
    reliability: Reliability = Reliability.PROBABLE


@dataclass(frozen=True)
class _Words:
    """The words of one name, each also without its trailing digits ("mychar2" -> "mychar")."""

    exact: tuple[str, ...]
    stripped: tuple[str, ...]
    exact_set: frozenset[str]
    stripped_set: frozenset[str]


def _split(text: str) -> list[str] | None:
    """The words of a text, or None when it is too long or has too many words to be a name."""
    if len(text) > MAX_MATCH_CHARS:
        return None
    words = [word for word in _WORDS.split(text.casefold()) if word]
    return words if len(words) <= MAX_MATCH_WORDS else None


def _words_of(name: str, clean: re.Pattern[str]) -> _Words | None:
    """The words of a name after `clean` took its repeat prefix or epoch suffix away."""
    words = _split(clean.sub("", name))
    if not words:
        return None
    stripped = tuple(word.rstrip(_DIGITS) or word for word in words)
    return _Words(tuple(words), stripped, frozenset(words), frozenset(stripped))


def _contains(name: _Words, tag: Sequence[str]) -> bool:
    """True when the words of `tag` are consecutive words of `name` (at most 20 x 20 steps)."""
    if len(tag) == 1:
        return tag[0] in name.exact_set or tag[0] in name.stripped_set
    size = len(tag)
    for start in range(len(name.exact) - size + 1):
        if all(
            word in (name.exact[start + k], name.stripped[start + k]) for k, word in enumerate(tag)
        ):
            return True
    return False


def _shown(tag: str) -> str:
    return escape_for_record(tag, limit=MAX_TAG_SHOWN_CHARS)


def _image_count(
    folder: str, counts: Mapping[str, int], tags: Mapping[str, int]
) -> tuple[int | None, bool]:
    declared = counts.get(folder)
    if declared:
        return declared, False
    return (max(tags.values()), True) if tags else (None, False)


def _folder(name: str, tags: Mapping[str, int], images: int | None, estimated: bool) -> TagFolder:
    top = sorted(tags.items(), key=lambda item: (-item[1], item[0]))[:MAX_TOP_TAGS]
    return TagFolder(
        escape_for_record(name, limit=MAX_FOLDER_CHARS),
        images,
        estimated,
        tuple(TagCount(_shown(tag), count) for tag, count in top),
        len(tags),
    )


_NAMES = ("output name", "file name", "folder name")


def _matched(tag: str, names: Mapping[str, _Words | None]) -> str | None:
    words = _split(tag.strip())
    if not words:
        return None
    return next((where for where in _NAMES if (n := names[where]) and _contains(n, words)), None)


def _candidates(
    folder: str,
    tags: Mapping[str, int],
    images: int,
    estimated: bool,
    names: Mapping[str, _Words | None],
) -> list[TriggerCandidate]:
    """The candidates of one folder: at most `MAX_CANDIDATES_EXAMINED`, the most frequent first.

    With an estimated image count (the largest tag count) every tag looks "always present", so
    only a tag that also matches a name is a candidate."""
    shown_folder = escape_for_record(folder, limit=MAX_FOLDER_CHARS)
    names = {**names, "folder name": _words_of(folder, _REPEAT_PREFIX)}
    threshold = TRIGGER_FRACTION * images
    qualifying = sorted(
        ((tag, count) for tag, count in tags.items() if count >= threshold),
        key=lambda item: (-item[1], item[0]),
    )[:MAX_CANDIDATES_EXAMINED]
    found = []
    for tag, count in qualifying:
        where = _matched(tag, names)
        if where is None and estimated:
            continue
        kind: CandidateKind = "likely_trigger" if where else "always_in_captions"
        found.append(
            TriggerCandidate(
                _shown(tag), shown_folder, count, images, count / images, kind, where, estimated
            )
        )
    found.sort(key=lambda candidate: candidate.kind != "likely_trigger")
    return found


def read_tags(metadata: Mapping[str, str], file_name: str) -> TagsInfo:
    """The tags of a file's metadata and its trigger candidates; never raises."""
    text = metadata.get(TAGS_KEY)
    if text is None:
        return TagsInfo()
    report = read_tag_frequency(text)
    if report is None:
        return TagsInfo(state="unreadable")
    dirs_text = metadata.get(DIRS_KEY)
    dirs = {} if dirs_text is None else (parse_dataset_dirs(dirs_text) or {})
    declared = {name: images for name, (_, images) in dirs.items() if images is not None}
    output = read_setting(metadata, _OUTPUT_NAME, "text")
    names = {
        "output name": None
        if output is None or not output.value
        else _words_of(output.value, _EPOCH_SUFFIX),
        "file name": _words_of(Path(file_name).stem, _EPOCH_SUFFIX),
    }
    folders: list[TagFolder] = []
    candidates: list[TriggerCandidate] = []
    for name, tags in report.counts.items():
        images, estimated = _image_count(name, declared, tags)
        folders.append(_folder(name, tags, images, estimated))
        if images:
            candidates += _candidates(name, tags, images, estimated, names)
    candidates.sort(key=lambda c: c.kind != "likely_trigger")
    return TagsInfo(
        state="ok",
        folders=tuple(folders[:MAX_FOLDERS_SHOWN]),
        folders_total=len(folders),
        candidates=tuple(candidates[:MAX_CANDIDATES_SHOWN]),
        candidates_total=len(candidates),
        skipped_entries=report.skipped,
    )
