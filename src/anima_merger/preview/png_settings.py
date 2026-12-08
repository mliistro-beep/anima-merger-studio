"""The settings of an image read back from its PNG (no Qt).

An image made by this app holds the whole request as JSON (`anima_merger_studio`, see
`image_metadata`): it is read first, and what it says is certain. Otherwise the `parameters` text
of A1111 / Forge is read (`png_parameters`): probable. A text of this app that cannot be read
(damaged, from another program that used the key) falls back to `parameters`. Files are known by
name only, with their SHA-256 when the picture says it; `named_files` finds them on disk.
"""

import json
from pathlib import Path
from typing import Final

from anima_merger.core.source_limits import MAX_RANDOM_SEED, MAX_SOURCES
from anima_merger.core.weights_names import MAX_WEIGHT
from anima_merger.core.weights_text import MAX_TEXT_CHARS
from anima_merger.i18n import t
from anima_merger.library.png_text import read_png_texts
from anima_merger.preview.image_metadata import PARAMETERS_KEY, SETTINGS_KEY
from anima_merger.preview.png_parameters import parameters_settings
from anima_merger.preview.png_settings_model import (
    NamedFile,
    Notes,
    PictureSettings,
    SettingsLora,
    SettingsMerge,
    clean_text,
    model_name,
    number,
    sha256_of,
    whole,
)
from anima_merger.preview.request import MAX_LORAS

__all__ = ["NamedFile", "PictureSettings", "picture_settings", "read_picture_settings"]

_KEYS: Final = frozenset({SETTINGS_KEY, PARAMETERS_KEY})
_NEW_BLOCKS: Final = ("keep_a", "from_source")
_MAX_METHOD_CHARS: Final = 64


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _entries(value: object) -> list[dict[str, object]]:
    return [_mapping(item) for item in value] if isinstance(value, list) else []


def _named(value: object, hashes: dict[str, object], digest: object = None) -> NamedFile | None:
    name = model_name(value)
    if name is None:
        return None
    return NamedFile(name, sha256=sha256_of(digest) or sha256_of(hashes.get(name)))


def _loras(
    request: dict[str, object], hashes: dict[str, object], notes: Notes
) -> tuple[SettingsLora, ...]:
    loras: list[SettingsLora] = []
    for item in _entries(request.get("loras"))[:MAX_LORAS]:
        file = _named(item.get("file"), hashes)
        if file is None:
            continue
        strength = notes.strength(file.name, item.get("strength", 1.0))
        if strength is not None:
            scale = notes.block_scale(file.name, item.get("block_scale"))
            loras.append(SettingsLora(file, strength, scale))
    return tuple(loras)


def _optional_text(value: object, limit: int) -> str | None:
    return clean_text(value, limit) if isinstance(value, str) and value.strip() else None


def _weight(value: object) -> float | None:
    found = number(value)
    return found if found is not None and -MAX_WEIGHT <= found <= MAX_WEIGHT else None


def _merge(value: object, hashes: dict[str, object], notes: Notes) -> SettingsMerge | None:
    if value is None:
        return None
    merge = _mapping(value)
    sources = [
        _named(s.get("file"), hashes, s.get("sha256")) for s in _entries(merge.get("sources"))
    ]
    method = _optional_text(merge.get("method"), _MAX_METHOD_CHARS)
    seed = whole(merge.get("random_seed"))
    if None in sources or not 2 <= len(sources) <= MAX_SOURCES or method is None:  # noqa: PLR2004
        notes.add(t("The temporary merge of the picture cannot be read: choose the model again."))
        return None
    new_blocks = merge.get("new_blocks")
    return SettingsMerge(
        sources=tuple(s for s in sources if s is not None),
        method=method,
        weights=_optional_text(merge.get("weights"), MAX_TEXT_CHARS),
        preset=_optional_text(merge.get("preset"), _MAX_METHOD_CHARS),
        random_seed=seed if seed is not None and 0 <= seed <= MAX_RANDOM_SEED else None,
        low=_weight(merge.get("low")),
        high=_weight(merge.get("high")),
        new_blocks=new_blocks
        if isinstance(new_blocks, str) and new_blocks in _NEW_BLOCKS
        else "keep_a",
    )


def _ours(text: str) -> PictureSettings | None:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    request = _mapping(_mapping(data).get("request"))
    if not request:
        return None
    hashes = _mapping(_mapping(data).get("sha256"))
    notes = Notes()
    merge = _merge(request.get("merge"), hashes, notes)
    width, height = notes.size(request.get("width"), request.get("height"))
    prompt, negative = request.get("prompt"), request.get("negative_prompt")
    return PictureSettings(
        maker="ours",
        prompt=clean_text(prompt) if isinstance(prompt, str) else "",
        negative=clean_text(negative) if isinstance(negative, str) else "",
        checkpoint=None if "merge" in request else _named(request.get("checkpoint"), hashes),
        merge=merge,
        loras=_loras(request, hashes, notes),
        width=width,
        height=height,
        steps=notes.steps(request.get("steps")),
        cfg=notes.cfg(request.get("cfg")),
        flow_shift=notes.flow_shift(request.get("flow_shift")),
        seed=notes.seed(request.get("seed")),
        sampler=notes.sampler(request.get("sampler")),
        notes=tuple(notes.items),
    )


def picture_settings(texts: dict[str, str]) -> PictureSettings | None:
    """The settings the PNG `texts` (`png_text`) say, or None when no known program wrote them."""
    ours = _ours(texts[SETTINGS_KEY]) if SETTINGS_KEY in texts else None
    if ours is not None:
        return ours
    return parameters_settings(texts[PARAMETERS_KEY]) if PARAMETERS_KEY in texts else None


def read_picture_settings(path: Path) -> PictureSettings | None:
    """The settings of the PNG at `path`; OSError when it cannot be read."""
    return picture_settings(read_png_texts(path, _KEYS))
