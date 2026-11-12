"""The tag frequencies of a LoRA (`ss_tag_frequency`) read as untrusted text.

The metadata of a file is free text: any tool can write anything in a safetensors header. The
text is parsed with pydantic (strict types: dataset name -> tag -> a whole count of 0 to 1e12) and
limited in size (`MAX_TAG_CHARS` characters) and in entries (`MAX_TAG_ENTRIES` pairs of dataset and
tag). An input that does not fit gives None, never an exception. Shared by the LoRA merge (which
sums the tags of its inputs) and by the LoRA analysis (which lists the most frequent ones).
Importing this module does not load torch.
"""

from dataclasses import dataclass
from typing import Annotated, Final

from pydantic import Field, StrictInt, StrictStr, TypeAdapter, ValidationError

TAGS_KEY: Final = "ss_tag_frequency"
MAX_TAG_CHARS: Final = 4 * 1024 * 1024  # of the tag text of one input, and of a summed one
MAX_TAG_ENTRIES: Final = 200_000  # (dataset, tag) pairs of one input
MAX_TAG_COUNT: Final = 10**12
MAX_NAME_CHARS: Final = 1000  # of a dataset name or a tag

_TagCount = Annotated[StrictInt, Field(ge=0, le=MAX_TAG_COUNT)]
_TagsAdapter: TypeAdapter[dict[str, dict[str, int]]] = TypeAdapter(
    dict[StrictStr, dict[StrictStr, _TagCount]]
)


def _parse(text: str) -> dict[str, dict[str, int]] | None:
    if len(text) > MAX_TAG_CHARS:
        return None
    try:
        counts = _TagsAdapter.validate_json(text)
    except (ValidationError, ValueError, RecursionError):
        return None
    if sum(len(tags) for tags in counts.values()) > MAX_TAG_ENTRIES:
        return None
    return counts


@dataclass(frozen=True)
class TagFrequency:
    """The counts that were kept, and how many (dataset, tag) entries were left out because the
    dataset name or the tag was longer than `MAX_NAME_CHARS`."""

    counts: dict[str, dict[str, int]]
    skipped: int


def read_tag_frequency(
    text: str, *, name_limit: int | None = MAX_NAME_CHARS
) -> TagFrequency | None:
    """dataset -> tag -> count from the text of `ss_tag_frequency`, or None when the text is too
    long, is not valid JSON, does not have that shape, or has too many entries. A dataset name or
    a tag over `name_limit` characters (default `MAX_NAME_CHARS`; None: no limit) is no real name:
    its entries are left out and counted (a name of a megabyte would only make every later step
    slow)."""
    parsed = _parse(text)
    if parsed is None:
        return None
    if name_limit is None:
        return TagFrequency(parsed, 0)
    kept: dict[str, dict[str, int]] = {}
    skipped = 0
    for dataset, tags in parsed.items():
        if len(dataset) > name_limit:
            skipped += len(tags)
            continue
        short = {tag: n for tag, n in tags.items() if len(tag) <= name_limit}
        skipped += len(tags) - len(short)
        kept[dataset] = short
    return TagFrequency(kept, skipped)


def parse_tag_frequency(text: str) -> dict[str, dict[str, int]] | None:
    """The counts without any limit on the length of a name (the LoRA merge sums them and has
    its own limits on the total) and without the number of skipped entries."""
    report = read_tag_frequency(text, name_limit=None)
    return None if report is None else report.counts
