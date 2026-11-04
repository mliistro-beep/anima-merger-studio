"""What a file the structure check rejected still shows: its generation and its key differences.

`detect_anima` stops at the first problem. For a file that has the Anima marker but fails the
layout check, this module finds the prefix, the block count (the highest block number plus one)
and, when that count is a known generation, which keys of its profile are missing and which keys
of the file are not in it. It reads the header only and never validates shapes. For a block
count that matches no generation there is no profile to compare with: both lists are empty.
"""

from dataclasses import dataclass

from anima_merger.core.analyze_types import NameList, bounded
from anima_merger.core.arch import GENERATIONS, MARKER_KEY, PREFIXES, build_profile
from anima_merger.core.io import SafetensorsHeader

_MAX_INDEX_DIGITS = 6


@dataclass(frozen=True)
class KeyDiff:
    prefix: str | None
    block_count: int | None
    generation: str | None
    variant: str | None
    missing: NameList
    extra: NameList


def _prefix_of(header: SafetensorsHeader) -> str | None:
    return next((p for p in PREFIXES if p + MARKER_KEY in header.tensors), None)


def _block_count(canonical: list[str]) -> int | None:
    found: set[int] = set()
    for name in canonical:
        if name.startswith("blocks."):
            digits = name[len("blocks.") :].split(".", 1)[0]
            if digits.isascii() and digits.isdigit() and len(digits) <= _MAX_INDEX_DIGITS:
                found.add(int(digits))
    return max(found) + 1 if found else None


def key_diff(header: SafetensorsHeader) -> KeyDiff:
    """The generation a rejected file seems to be, and the keys that differ from its profile."""
    prefix = _prefix_of(header)
    if prefix is None:
        return KeyDiff(None, None, None, None, NameList(), NameList())
    stray = [key for key in header.tensors if not key.startswith(prefix)]
    canonical = [key[len(prefix) :] for key in header.tensors if key.startswith(prefix)]
    count = _block_count(canonical)
    spec = None if count is None else GENERATIONS.get(count)
    if spec is None:
        return KeyDiff(prefix, count, None, None, NameList(), bounded(stray))
    variant = next(
        (
            v
            for v in spec.variants
            if any(n.startswith(g.key_prefix) for g in v.opaque_groups for n in canonical)
        ),
        None,
    )
    profile = build_profile(spec, variant)
    opaque = tuple(group.key_prefix for group in profile.opaque_groups)
    plain = {name for name in canonical if not name.startswith(opaque)}
    return KeyDiff(
        prefix,
        count,
        spec.name,
        None if variant is None else variant.name,
        bounded(prefix + key for key in profile.tensors.keys() - plain),
        bounded([*stray, *(prefix + key for key in plain - profile.tensors.keys())]),
    )
