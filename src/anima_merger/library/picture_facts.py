"""What one picture tells the Library: a training sample, a generated image, a picture beside.

- A sample of kohya sd-scripts is known by its name in the `sample` folder of a training:
  `{output_name}_e{epoch:06d}_{nn}_{yyyymmddHHMMSS}_{seed}.png` (`{steps:06d}` instead of
  `e{epoch}` when sampled by steps; no output name, no seed are possible). Certain for that tool.
- An image made by this app (`anima_merger_studio` text) or by Anima LoRA Studio
  (`anima_lora_studio`) names its LoRAs by file name; this app saves their SHA-256 too. The other
  values (prompt, seed) are kept only when they have the expected type.
- A picture beside a LoRA file (`acl.preview.png`, `acl.png`) needs nothing read.

Every text comes from a file: it is untrusted, escaped (`escape_for_record`) and shortened.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.escape import escape_for_record
from anima_merger.library.model import (
    MAX_PICTURE_LORAS,
    MAX_TEXT_CHARS,
    PictureFacts,
    PictureLora,
)

MERGER_KEY: Final = "anima_merger_studio"
STUDIO_KEY: Final = "anima_lora_studio"
MERGER_NAME: Final = "Anima Merger Studio"
STUDIO_NAME: Final = "Anima LoRA Studio"
PICTURE_KEYS: Final = frozenset({MERGER_KEY, STUDIO_KEY})

_SAMPLE = re.compile(
    r"(?:(?P<name>.+)_)?(?:e(?P<epoch>\d{6})|(?P<steps>\d{6}))_\d{2}_\d{14}(?:_(?P<seed>\d+))?\.png"
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class SampleName:
    run_name: str | None
    epoch: int | None
    steps: int | None
    seed: int | None


def _number(text: str | None) -> int | None:
    return None if text is None else int(text)


def sample_name(name: str) -> SampleName | None:
    """What the name of a training sample says, or None when it is not such a name."""
    match = _SAMPLE.fullmatch(name)
    if match is None:
        return None
    return SampleName(
        match["name"], _number(match["epoch"]), _number(match["steps"]), _number(match["seed"])
    )


def plain_name(text: str) -> str:
    """A name in the form the pictures keep it (spaces folded, escaped, shortened): names of
    files and trainings are compared in this form."""
    return escape_for_record(" ".join(text.split()), limit=MAX_TEXT_CHARS)


_line = plain_name


def _file_name(value: object) -> str | None:
    """The last part of a path written on any system, or None when it is no usable name."""
    if not isinstance(value, str):
        return None
    name = re.split(r"[\\/]", value)[-1]
    return _line(name) if name.strip() else None


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _seed(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _prompt(value: object) -> str | None:
    return _line(value) if isinstance(value, str) and value.strip() else None


def _loras(names: list[str], hashes: dict[str, object]) -> tuple[PictureLora, ...]:
    loras: dict[str, PictureLora] = {}
    for name in names:
        if name in loras or len(loras) == MAX_PICTURE_LORAS:
            continue
        digest = hashes.get(name)
        valid = isinstance(digest, str) and _SHA256.fullmatch(digest) is not None
        loras[name] = PictureLora(name=name, sha256=digest if valid else None)
    return tuple(loras.values())


@dataclass(frozen=True)
class _Made:
    generator: str
    loras: tuple[PictureLora, ...]
    prompt: str | None
    seed: int | None


def _json(text: str) -> dict[str, object]:
    try:
        return _mapping(json.loads(text))
    except (ValueError, RecursionError):  # not JSON, or nested so deep that it is no settings
        return {}


def _entries(value: object) -> list[dict[str, object]]:
    return [_mapping(item) for item in value] if isinstance(value, list) else []


def _ours(text: str) -> _Made | None:
    settings = _json(text)
    request = _mapping(settings.get("request"))
    names = [_file_name(item.get("file")) for item in _entries(request.get("loras"))]
    loras = _loras([name for name in names if name], _mapping(settings.get("sha256")))
    if not loras:
        return None
    return _Made(MERGER_NAME, loras, _prompt(request.get("prompt")), _seed(request.get("seed")))


def _studios(text: str) -> _Made | None:
    entry = _mapping(_json(text).get("entry"))
    names = [
        _file_name(item.get("path"))
        for item in _entries(entry.get("loras"))
        if item.get("enabled", True) is not False
    ]
    loras = _loras([name for name in names if name], {})
    if not loras:
        return None
    return _Made(STUDIO_NAME, loras, _prompt(entry.get("prompt")), _seed(entry.get("seed")))


def _made(texts: dict[str, str]) -> _Made | None:
    ours = _ours(texts[MERGER_KEY]) if MERGER_KEY in texts else None
    if ours is not None:
        return ours
    return _studios(texts[STUDIO_KEY]) if STUDIO_KEY in texts else None


def picture_from_texts(
    path: Path, size: int, mtime_ns: int, texts: dict[str, str], *, in_sample: bool
) -> PictureFacts | None:
    """The facts of the PNG at `path` from its `texts` (`png_text`), or None when it is neither
    an image made with LoRAs by a known generator nor (`in_sample`: in a `sample` folder) a
    training sample."""
    made = _made(texts)
    if made is not None:
        return PictureFacts(
            path=path,
            size=size,
            mtime_ns=mtime_ns,
            kind="generated",
            generator=made.generator,
            loras=made.loras,
            prompt=made.prompt,
            seed=made.seed,
        )
    sample = sample_name(path.name) if in_sample else None
    if sample is None:
        return None
    return PictureFacts(
        path=path,
        size=size,
        mtime_ns=mtime_ns,
        kind="sample",
        run_name=None if sample.run_name is None else _line(sample.run_name),
        epoch=sample.epoch,
        steps=sample.steps,
        seed=sample.seed,
    )


def beside_picture(path: Path, size: int, mtime_ns: int) -> PictureFacts:
    """A picture beside a LoRA file: its place says which file it shows."""
    return PictureFacts(path=path, size=size, mtime_ns=mtime_ns, kind="beside")
