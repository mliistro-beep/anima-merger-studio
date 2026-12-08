"""The `parameters` text of A1111 and Forge read back as picture settings (no Qt).

The layout is the one these programs write: the prompt (one or more lines, with the LoRAs as
`<lora:NAME:STRENGTH>` tags), a line that starts with `Negative prompt:` (it may go on over
several lines), and a last line of `Key: value` pairs separated by commas that starts with
`Steps:` (a value with commas is in double quotes). The keys read are Steps, Sampler, CFG scale,
Seed, Size, Model, Model hash, Lora hashes and Flow shift (written by this app); the others are
ignored. What is read is probable, never certain: another program may write a value differently,
and its sampler or its model may not be the one of Anima.
"""

import json
import re
from typing import Final

from anima_merger.preview.png_settings_model import (
    NamedFile,
    Notes,
    PictureSettings,
    SettingsLora,
    clean_text,
    model_name,
    short_hash_of,
)
from anima_merger.preview.request import MAX_LORAS

_NEGATIVE: Final = "Negative prompt:"
_VALUES_START: Final = "Steps:"
_PAIR = re.compile(r'\s*(\w[\w \-/]*):\s*("(?:\\.|[^\\"])*"|[^,]*)(?:,|$)')
_LORA_TAG = re.compile(r"<lora:([^:<>]+):([^:<>]+)(?::[^<>]*)?>")
_SIZE = re.compile(r"\s*(\d+)\s*x\s*(\d+)\s*")


def _unquoted(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':  # noqa: PLR2004 - the two quotes
        try:
            found = json.loads(value)
        except ValueError:
            return value[1:-1]
        return found if isinstance(found, str) else value[1:-1]
    return value


def _pairs(line: str) -> dict[str, str]:
    """The `Key: value` pairs of the last line (the first of a key wins)."""
    pairs: dict[str, str] = {}
    for key, value in _PAIR.findall(line):
        pairs.setdefault(key.strip(), _unquoted(value))
    return pairs


def _lora_hashes(text: str | None) -> dict[str, str]:
    """`name: hash, name: hash` of the Lora hashes value: name -> short hash."""
    found: dict[str, str] = {}
    for part in (text or "").split(","):
        name, _, digest = part.partition(":")
        short = short_hash_of(digest)
        if name.strip() and short is not None:
            found.setdefault(name.strip(), short)
    return found


def _split(text: str) -> tuple[list[str], list[str], str | None]:
    """The prompt lines, the negative lines and the line of values (None when there is none)."""
    lines = text.splitlines()
    values = lines.pop() if lines and lines[-1].lstrip().startswith(_VALUES_START) else None
    start = next((i for i, line in enumerate(lines) if line.startswith(_NEGATIVE)), None)
    if start is None:
        return lines, [], values
    negative = [lines[start][len(_NEGATIVE) :].lstrip(), *lines[start + 1 :]]
    return lines[:start], negative, values


def _loras(prompt: list[str], hashes: dict[str, str], notes: Notes) -> tuple[SettingsLora, ...]:
    loras: list[SettingsLora] = []
    for raw_name, raw_strength in _LORA_TAG.findall("\n".join(prompt)):
        name = model_name(raw_name)
        if name is None or any(lora.file.name == name for lora in loras):
            continue
        strength = notes.strength(name, raw_strength)
        if strength is None:
            continue
        if len(loras) == MAX_LORAS:
            break
        loras.append(
            SettingsLora(NamedFile(name, short_hash=hashes.get(raw_name.strip())), strength)
        )
    return tuple(loras)


def _text(lines: list[str]) -> str:
    """The lines without their LoRA tags, spaces folded, empty ends left out."""
    kept = [" ".join(_LORA_TAG.sub(" ", line).split()) for line in lines]
    return clean_text("\n".join(kept).strip())


def _checkpoint(values: dict[str, str]) -> NamedFile | None:
    name = model_name(values.get("Model"))
    return (
        None
        if name is None
        else NamedFile(name, short_hash=short_hash_of(values.get("Model hash")))
    )


def _size(values: dict[str, str], notes: Notes) -> tuple[int | None, int | None]:
    text = values.get("Size")
    if text is None:
        return None, None
    match = _SIZE.fullmatch(text)
    return notes.size(*(match.groups() if match else (text, None)))


def parameters_settings(text: str) -> PictureSettings | None:
    """The settings in the `parameters` text, or None when it has no line of values (`Steps: ...`):
    without it the text is only a caption, not the settings of a generation."""
    if not text.strip():
        return None
    prompt, negative, line = _split(text)
    if line is None:
        return None
    values = _pairs(line)
    notes = Notes()
    loras = _loras(prompt, _lora_hashes(values.get("Lora hashes")), notes)
    width, height = _size(values, notes)
    return PictureSettings(
        maker="a1111",
        prompt=_text(prompt),
        negative=_text(negative),
        checkpoint=_checkpoint(values),
        loras=loras,
        width=width,
        height=height,
        steps=notes.steps(values.get("Steps")),
        cfg=notes.cfg(values.get("CFG scale")),
        flow_shift=notes.flow_shift(values.get("Flow shift")),
        seed=notes.seed(values.get("Seed")),
        sampler=notes.sampler(values.get("Sampler")),
        notes=tuple(notes.items),
    )
