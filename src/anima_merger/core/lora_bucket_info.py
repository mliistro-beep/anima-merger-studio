"""`ss_bucket_info` summed up in one line: how many buckets, images and which sizes.

sd-scripts groups the training images by aspect ratio ("buckets") and writes, for each bucket,
its resolution and how many images went in it, repeats included. The summary is "N buckets,
M images (with repeats), smallest to largest", the sizes ordered by area and then by width.

The text is untrusted JSON: at most `MAX_BUCKET_CHARS` characters and `MAX_BUCKETS` buckets, each
with two whole sides from 1 to `MAX_SIDE` and a whole count from 0 to `MAX_COUNT`; anything else
is "not readable", never an error. Reliability: declared by the training tool (probable).
"""

import json
from collections.abc import Mapping
from typing import Final

from anima_merger.core.lora_setting import Setting

BUCKET_KEY: Final = "ss_bucket_info"
MAX_BUCKET_CHARS: Final = 262_144
MAX_BUCKETS: Final = 4096
MAX_SIDE: Final = 65_536
MAX_COUNT: Final = 10**9


def _whole(value: object, low: int, high: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if low <= value <= high else None


def _bucket(item: object) -> tuple[int, int, int] | None:
    if not isinstance(item, dict):
        return None
    size = item.get("resolution")
    if not isinstance(size, list) or len(size) != 2:
        return None
    width, height = (_whole(side, 1, MAX_SIDE) for side in size)
    count = _whole(item.get("count"), 0, MAX_COUNT)
    if width is None or height is None or count is None:
        return None
    return width, height, count


def _buckets(raw: str) -> list[tuple[int, int, int]] | None:
    if len(raw) > MAX_BUCKET_CHARS:
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):  # nesting too deep for Python: not readable
        return None
    table = parsed.get("buckets") if isinstance(parsed, dict) else None
    if not isinstance(table, dict) or not 1 <= len(table) <= MAX_BUCKETS:
        return None
    found = [_bucket(item) for item in table.values()]
    return None if None in found else [item for item in found if item is not None]


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def bucket_setting(metadata: Mapping[str, str]) -> Setting | None:
    """The summary of `ss_bucket_info`, or None when the metadata has no such key."""
    raw = metadata.get(BUCKET_KEY)
    if raw is None:
        return None
    buckets = _buckets(raw)
    if buckets is None:
        return Setting(BUCKET_KEY, None)
    sizes = sorted({(w * h, w, h) for w, h, _ in buckets})
    smallest, largest = f"{sizes[0][1]}x{sizes[0][2]}", f"{sizes[-1][1]}x{sizes[-1][2]}"
    span = smallest if smallest == largest else f"{smallest} to {largest}"
    images = sum(count for _, _, count in buckets)
    return Setting(
        BUCKET_KEY,
        f"{_plural(len(buckets), 'bucket')}, {_plural(images, 'image')} (with repeats), {span}",
    )
