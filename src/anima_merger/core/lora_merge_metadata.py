"""The metadata of a merged LoRA: what each option writes, and what is never copied.

The metadata of the sources is untrusted text (any tool can write anything in a safetensors
header). What is checked, exactly:

- the tag frequencies (`ss_tag_frequency`) are parsed with pydantic (strict types, counts 0 to
  1e12) and limited in size and entries, and summed with a running cap; an input that does not
  fit is left out with a warning;
- `ss_base_model_version` and `ss_network_module` are kept only as plain text of at most 128
  characters, and only when every input has the same value; otherwise they are left out with a
  warning;
- the entries `first` and `all` copy are NOT validated as to their meaning: they are copied as
  they are, as text, except that an entry whose key or value has control characters (other than
  newline and tab) or is too long (`MAX_COPY_KEY_CHARS`, `MAX_COPY_VALUE_CHARS`) is skipped and
  counted in one warning;
- the size of the whole metadata is measured as the JSON the writer builds
  (`encoded_size`) against `MAX_METADATA_BYTES`, which leaves room for the tensor entries.

Four options (`MetadataMode`):

- `merged` (default): the recipe, the few training keys that are still true (below) and
  `ss_tag_frequency` summed across the inputs, as valid JSON;
- `minimal`: the recipe and the training keys that are still true, no tags;
- `first`: the metadata of the first LoRA, plus the recipe and the true training keys;
- `all`: the metadata of every LoRA under the prefix `loraN.` (N from 1), plus the recipe.

Never copied, in any option: the `anima_merger.*` keys of the sources (the recipe, a remap stamp,
the mark of a text encoder part: they describe the source, not the result) and, in `first`, the
hashes of the sd-scripts (`sshs_model_hash`, `modelspec.hash_sha256`, `sshs_legacy_hash`), which
are false for the new tensors, and `ss_network_args`, which describes the network of the source,
not the merged one.

The true training keys: the merged module ranks are written to the file, so `ss_network_dim` is
the rank of the output only when every module has the same one (it can differ: modules in one
LoRA only keep their rank, and an SVD rank can be capped by the size of a module), and the key
is left out otherwise (a missing key never lies; the loaders read the shapes, not this key).
`ss_network_alpha` is the same number, because the alpha of every output module is its rank (kohya)
or absent (PEFT, scale 1). In `first`, the values of the first LoRA for these keys are replaced by
the true ones or removed.

The metadata is built once per merge (`build_metadata`, which parses the tags); the recipe, which
gets its hashes and energy later, is put in with `MetadataResult.with_recipe`.
"""

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, StrictStr, StringConstraints, TypeAdapter, ValidationError

from anima_merger.core import lora_tag_frequency as _tags
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.io import short_text
from anima_merger.core.lora_merge_errors import MetadataTooLarge
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.messages import count_phrase, message
from anima_merger.core.precision import DATA_HASH_KEYS, LEGACY_HASH_KEY
from anima_merger.core.recipe import RECIPE_KEY, plain_text
from anima_merger.core.safety_types import Code, Finding, messages, warning

TAGS_KEY = _tags.TAGS_KEY
MAX_TAG_CHARS = _tags.MAX_TAG_CHARS  # the merge tests import the limits from this module
MAX_TAG_ENTRIES = _tags.MAX_TAG_ENTRIES
_parse_tags = _tags.parse_tag_frequency  # a name of its own: a test replaces it to count calls
OWN_PREFIX = "anima_merger."
DIM_KEY = "ss_network_dim"
ALPHA_KEY = "ss_network_alpha"
_KEPT_IF_SAME = ("ss_base_model_version", "ss_network_module")
# Keys and values together, as the JSON of the header: the header limit is 16 MiB, and the rest
# is for the tensor entries (three per module, a few hundred bytes each, a few thousand modules).
MAX_METADATA_BYTES = 12 * 1024 * 1024
MAX_COPY_KEY_CHARS = 256  # a key `first` or `all` copies
MAX_COPY_VALUE_CHARS = MAX_TAG_CHARS  # a value `first` or `all` copies: ss_tag_frequency fits
_TAG_ENTRY_OVERHEAD = 8  # characters of JSON around a tag: quotes, colon, comma, a short count
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # control characters but \n and \t
_NOT_COPIED = frozenset({"ss_network_args"})
_MAX_SHORT_CHARS = 128

_ShortText = Annotated[
    StrictStr, StringConstraints(max_length=_MAX_SHORT_CHARS), AfterValidator(plain_text)
]
_ShortTextAdapter: TypeAdapter[str] = TypeAdapter(_ShortText)


@dataclass(frozen=True)
class SourceMetadata:
    """The metadata of one input LoRA, with the file it came from (for the messages)."""

    path: Path
    metadata: Mapping[str, str]


@dataclass(frozen=True)
class MetadataResult:
    """The metadata to write, and what the user has to be told about it."""

    metadata: Mapping[str, str]
    findings: tuple[Finding, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)

    def with_recipe(self, recipe_json: str) -> "MetadataResult":
        """A copy with another recipe text and nothing else changed (nothing is parsed again).
        The size was checked with a recipe of about the same length."""
        return replace(self, metadata={**self.metadata, RECIPE_KEY: recipe_json})


def build_metadata(
    mode: MetadataMode,
    sources: Sequence[SourceMetadata],
    recipe_json: str,
    *,
    rank: int | None,
) -> MetadataResult:
    """The metadata of the output for `mode`; `rank` is the one rank of every output module, or
    None when they differ. Raises MetadataTooLarge when it would not fit a header."""
    found: list[Finding] = []
    true_keys, key_findings = _true_training_keys(sources, rank)
    if mode is MetadataMode.ALL:
        base, skipped = _all(sources)
        found += _skipped_findings(skipped)
    elif mode is MetadataMode.FIRST:
        copied, skipped = _first(sources[0])
        base = {**copied, **true_keys}
        found += _skipped_findings(skipped)
    else:
        base = dict(true_keys)
        found += key_findings
        if mode is MetadataMode.MERGED:
            tags, tag_findings = _summed_tags(sources)
            found += tag_findings
            if tags is not None:
                base[TAGS_KEY] = tags
    result = {**base, RECIPE_KEY: recipe_json}
    _check_size(result, sources[0].path)
    return MetadataResult(result, tuple(found))


def _own_free(metadata: Mapping[str, str]) -> dict[str, str]:
    """The metadata without the keys this app writes about its own files."""
    return {key: value for key, value in metadata.items() if not key.startswith(OWN_PREFIX)}


def _unshowable(text: str) -> bool:
    """True for text with control characters (but newline and tab) or with the invisible, private,
    unassigned and separator characters the recipe forbids (`FORBIDDEN_CATEGORIES`)."""
    if _CONTROL.search(text):
        return True
    return not text.isascii() and any(
        unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in text if not char.isascii()
    )


def _copyable(metadata: Mapping[str, str], skipped: list[str]) -> dict[str, str]:
    """The entries that can be copied as they are; the keys of the others go to `skipped`."""
    kept: dict[str, str] = {}
    for key, value in _own_free(metadata).items():
        if (
            len(key) > MAX_COPY_KEY_CHARS
            or len(value) > MAX_COPY_VALUE_CHARS
            or _unshowable(key)
            or _unshowable(value)
        ):
            skipped.append(key)
        else:
            kept[key] = value
    return kept


def _first(source: SourceMetadata) -> tuple[dict[str, str], list[str]]:
    skipped: list[str] = []
    stale = {*DATA_HASH_KEYS, LEGACY_HASH_KEY, DIM_KEY, ALPHA_KEY, *_NOT_COPIED}
    kept = _copyable(source.metadata, skipped)
    return {key: value for key, value in kept.items() if key not in stale}, skipped


def _all(sources: Sequence[SourceMetadata]) -> tuple[dict[str, str], list[str]]:
    skipped: list[str] = []
    copied = {
        f"lora{number}.{key}": value
        for number, source in enumerate(sources, start=1)
        for key, value in _copyable(source.metadata, skipped).items()
    }
    return copied, skipped


def _skipped_findings(skipped: list[str]) -> list[Finding]:
    if not skipped:
        return []
    return [
        warning(
            Code.METADATA_ENTRIES_SKIPPED,
            f"{count_phrase('metadata entry was', 'metadata entries were', skipped)} not copied "
            "because the key or the value has control characters (other than newline and tab), "
            "invisible or separator characters, or is too long (over "
            f"{MAX_COPY_KEY_CHARS} characters for a key, {MAX_COPY_VALUE_CHARS} for a value). "
            "The weights are not affected; the entries are only information. Keep the "
            "original LoRAs if you need them",
        )
    ]


def _plain(value: str) -> str | None:
    """`value` if it is a short plain text, else None."""
    try:
        return _ShortTextAdapter.validate_python(value)
    except ValidationError:
        return None


def _true_training_keys(
    sources: Sequence[SourceMetadata], rank: int | None
) -> tuple[dict[str, str], list[Finding]]:
    """(the true training keys, the warnings about the ones left out)."""
    keys: dict[str, str] = {}
    left_out: list[str] = []
    if rank is not None:
        keys[DIM_KEY] = str(rank)
        keys[ALPHA_KEY] = str(rank)
    for key in _KEPT_IF_SAME:
        values = {source.metadata.get(key) for source in sources}
        if values == {None}:
            continue
        (only,) = values if len(values) == 1 else (None,)
        kept = None if only is None else _plain(only)
        if kept is not None:
            keys[key] = kept
        else:
            why = "the inputs differ" if len(values) > 1 else "it is not plain text"
            left_out.append(f"{key} ({why})")
    if not left_out:
        return keys, []
    return keys, [
        warning(
            Code.METADATA_KEYS_LEFT_OUT,
            f"These training keys were left out of the metadata: {', '.join(left_out)}. A key is "
            "kept only when every input has the same plain text value (at most "
            f"{_MAX_SHORT_CHARS} characters, no control characters). The weights are not affected",
        )
    ]


def _summed_tags(sources: Sequence[SourceMetadata]) -> tuple[str | None, list[Finding]]:
    """(the summed `ss_tag_frequency` text or None, the warnings).

    The total is capped while it grows (entries and estimated characters), so oversized input
    never builds a large combined dictionary."""
    total: dict[str, dict[str, int]] = {}
    entries = chars = 0
    unreadable: list[str] = []
    for source in sources:
        text = source.metadata.get(TAGS_KEY)
        if text is None:
            continue
        counts = _parse_tags(text)
        if counts is None:
            unreadable.append(str(source.path))
            continue
        for dataset, tags in counts.items():
            into = total.setdefault(dataset, {})
            for tag, count in tags.items():
                if tag not in into:
                    entries += 1
                    chars += len(dataset) + len(tag) + _TAG_ENTRY_OVERHEAD
                    if entries > MAX_TAG_ENTRIES or chars > MAX_TAG_CHARS:
                        return None, [*_unreadable_findings(unreadable), _too_long()]
                into[tag] = into.get(tag, 0) + count
    found = _unreadable_findings(unreadable)
    if not total:
        return None, found
    text = json.dumps(total, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if len(text) > MAX_TAG_CHARS:
        return None, [*found, _too_long()]
    return text, found


def _too_long() -> Finding:
    return warning(Code.METADATA_TAGS_TOO_LONG, _TOO_LONG)


_TOO_LONG = (
    "The summed tag frequencies are too long to store (over "
    f"{MAX_TAG_CHARS // (1024 * 1024)} MiB or {MAX_TAG_ENTRIES} tags), so they were left out. "
    "Use the minimal metadata option to get the same result without tags"
)


def _unreadable_findings(unreadable: list[str]) -> list[Finding]:
    if not unreadable:
        return []
    return [
        warning(
            Code.METADATA_TAGS_UNREADABLE,
            f"The tag frequencies (ss_tag_frequency) of {count_phrase('LoRA', 'LoRAs', unreadable)}"
            " could not be read (not valid JSON, not the expected shape, or too big), so they are "
            "left out of the merged tags. Nothing is wrong with the merged weights: the tags are "
            "only information for people and tools that read them",
        )
    ]


def encoded_size(metadata: Mapping[str, str]) -> int:
    """The characters the metadata takes in the header the writer builds (JSON with ASCII
    escapes and compact separators): a control or astral character takes 6 or 12, not 1."""
    return len(json.dumps(metadata, ensure_ascii=True, separators=(",", ":"))) - 2


def _check_size(metadata: Mapping[str, str], path: Path) -> None:
    size = encoded_size(metadata)
    if size > MAX_METADATA_BYTES:
        raise MetadataTooLarge(
            message(
                path,
                f"the metadata to write would take {size} bytes in the header of the file, "
                f"above the {MAX_METADATA_BYTES} a merged LoRA may carry (the first key is "
                f"{short_text(next(iter(metadata)))})",
                "Choose the merged or minimal metadata option, which do not copy the metadata "
                "of every input",
            )
        )
