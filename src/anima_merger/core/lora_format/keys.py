"""Sort the keys of a LoRA file into modules, and refuse the ones this version cannot read.

Two formats are plain LoRA: kohya (`lora_unet_<name>.lora_down.weight`, `.lora_up.weight` and
`.alpha`, where `<name>` is the module path with underscores) and PEFT (`diffusion_model.<module
path>.lora_A.weight` and `.lora_B.weight`, and an `.alpha` when the file has one). Text encoder
keys (`lora_te_<name>.lora_down.weight`...) are kohya only and are sorted the same way, apart
from the DiT ones; they are matched to the Qwen3 0.6B table. A name such as `lora_te1_` (SD,
SDXL) is a text encoder key that matches nothing. Nothing here reads tensor data.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.arch import (
    KOHYA_TE_PREFIX,
    KOHYA_UNET_PREFIX,
    PEFT_DIT_PREFIX,
    ArchProfile,
    LoraTarget,
    TextEncoderProfile,
)
from anima_merger.core.lora_format.errors import (
    LoraBlockOutOfRange,
    LoraKeyMismatch,
    MixedLoraFormats,
    UnsupportedLoraType,
)
from anima_merger.core.lora_format.model import LoraFileFormat
from anima_merger.core.messages import count_phrase, message

_KOHYA_DIT_START = f"{KOHYA_UNET_PREFIX}_"
# The kohya text encoder prefix with an optional number: lora_te_ (Anima), lora_te1_ and
# lora_te2_ (SD and SDXL, which match nothing).
_TEXT_ENCODER_START = re.compile(re.escape(KOHYA_TE_PREFIX) + r"\d*_")

_NO_MODULE = ("key that matches no module", "keys that match no module")

_KOHYA_SUFFIXES = {"lora_down.weight": "down", "lora_up.weight": "up", "alpha": "alpha"}
_PEFT_SUFFIXES = {".lora_A.weight": "down", ".lora_B.weight": "up", ".alpha": "alpha"}

# Parts of a key that mark a LoRA variant which is not a plain low-rank pair.
_VARIANT_MARKERS = (
    (".hada_", "LoHa"),
    (".lokr_", "LoKr"),
    (".dora_scale", "DoRA"),
    (".lora_magnitude_vector", "DoRA"),  # PEFT
    (".lora_mid.", "LoCon"),  # kohya LoCon / Tucker
    (".oft_", "OFT"),
)
_DIFF_SUFFIXES = (".diff", ".diff_b")
_DIFF_NAME = "full-weight difference (.diff)"

_BLOCK_INDEX = re.compile(r"(?:^|[._])blocks[._](\d{1,6})(?:[._]|$)")
_ADAPTER_NAME = "llm_adapter"


@dataclass(frozen=True)
class ModuleKeys:
    """The tensor keys found for one module; None for the ones the file does not have."""

    down: str | None = None
    up: str | None = None
    alpha: str | None = None

    def present(self) -> tuple[str, ...]:
        """The keys the file has for this module."""
        return tuple(key for key in (self.down, self.up, self.alpha) if key is not None)


@dataclass(frozen=True)
class KeyScan:
    """The keys of a file by role, before the module names are matched to a profile."""

    file_format: LoraFileFormat | None  # "kohya", "peft", or None when no key was recognized
    modules: Mapping[str, ModuleKeys]  # kohya name or module path -> keys
    text_encoder_modules: Mapping[str, ModuleKeys]  # kohya name -> keys
    text_encoder_unknown: tuple[str, ...]  # lora_te* keys without a lora_down/lora_up/alpha suffix
    unknown: tuple[str, ...]  # keys with an unknown prefix or suffix


def _variant_names(keys: Iterable[str]) -> list[str]:
    names: set[str] = set()
    for key in keys:
        names.update(name for marker, name in _VARIANT_MARKERS if marker in key)
        if key.endswith(_DIFF_SUFFIXES):
            names.add(_DIFF_NAME)
    return sorted(names)


def _kohya_parts(key: str) -> tuple[str, str] | None:
    """(module name, role) of a kohya key, or None when its suffix is not a LoRA tensor."""
    name, _, suffix = key.partition(".")
    role = _KOHYA_SUFFIXES.get(suffix)
    return None if role is None else (name, role)


def _split(key: str) -> tuple[LoraFileFormat, str, str] | None:
    """(format, module name, role) of a DiT key, or None when it is not one."""
    if key.startswith(_KOHYA_DIT_START):
        parts = _kohya_parts(key)
        return None if parts is None else ("kohya", *parts)
    if key.startswith(PEFT_DIT_PREFIX):
        rest = key[len(PEFT_DIT_PREFIX) :]
        for suffix, role in _PEFT_SUFFIXES.items():
            if rest.endswith(suffix):
                return ("peft", rest[: -len(suffix)], role)
    return None


def scan_keys(path: Path, keys: Iterable[str]) -> KeyScan:
    """Classify the keys; UnsupportedLoraType and MixedLoraFormats are raised here."""
    keys = list(keys)
    variants = _variant_names(keys)
    if variants:
        shown = [k for k in keys if _variant_names([k])]
        raise UnsupportedLoraType(
            message(
                path,
                f"this LoRA is of type {', '.join(variants)} "
                f"({count_phrase('key', 'keys', shown)}), not a plain LoRA",
                "Only plain LoRA (lora_down/lora_up or lora_A/lora_B pairs) is supported. "
                "Use a plain LoRA, or train this one again as plain LoRA",
            )
        )
    found: dict[LoraFileFormat, dict[str, dict[str, str]]] = {"kohya": {}, "peft": {}}
    text_encoder: dict[str, dict[str, str]] = {}
    text_encoder_unknown: list[str] = []
    unknown: list[str] = []
    for key in keys:
        if _TEXT_ENCODER_START.match(key):
            te_parts = _kohya_parts(key)
            if te_parts is None:
                text_encoder_unknown.append(key)
            else:
                text_encoder.setdefault(te_parts[0], {})[te_parts[1]] = key
            continue
        parts = _split(key)
        if parts is None:
            unknown.append(key)
            continue
        kind, name, role = parts
        found[kind].setdefault(name, {})[role] = key
    text_encoder_count = len(text_encoder_unknown) + sum(
        len(roles) for roles in text_encoder.values()
    )
    if found["peft"] and (found["kohya"] or text_encoder_count):
        raise MixedLoraFormats(
            message(
                path,
                f"keys of two LoRA formats are mixed: kohya ({len(found['kohya'])} modules "
                f"and {text_encoder_count} text encoder keys) and PEFT ({len(found['peft'])} "
                "modules)",
                "A file has to use one format. Use the LoRA as the training tool saved it, "
                "or save it again in one format",
            )
        )
    fmt: LoraFileFormat | None = None
    if found["peft"]:
        fmt = "peft"
    elif found["kohya"] or text_encoder_count:
        fmt = "kohya"
    modules = {name: ModuleKeys(**roles) for name, roles in found[fmt or "kohya"].items()}
    te_modules = {name: ModuleKeys(**roles) for name, roles in text_encoder.items()}
    return KeyScan(fmt, modules, te_modules, tuple(text_encoder_unknown), tuple(unknown))


def resolve_modules(
    path: Path, profile: ArchProfile, scan: KeyScan
) -> Mapping[str, tuple[str, ModuleKeys]]:
    """Match the module names to the profile: module path -> (name in the file, its keys).

    Names the profile does not know are an error: LoraBlockOutOfRange when they are blocks past
    the end of the profile, LoraKeyMismatch otherwise (together with the unknown keys).
    """
    table = profile.lora_by_kohya if scan.file_format == "kohya" else profile.lora_targets
    resolved, stray = _match(table, scan.modules)
    _check_blocks(path, profile, table, stray)
    unmatched = [key for name in stray for key in scan.modules[name].present()]
    unmatched += scan.unknown
    if unmatched:
        raise LoraKeyMismatch(
            message(
                path,
                "this does not look like an Anima LoRA: "
                + count_phrase(
                    "key that matches no module", "keys that match no module", unmatched
                ),
                "Use a LoRA made for Anima (plain LoRA, kohya or PEFT format) with the "
                f"{profile.generation.label} model",
            )
        )
    return resolved


def resolve_text_encoder(
    path: Path, text_encoder: TextEncoderProfile, scan: KeyScan
) -> Mapping[str, tuple[str, ModuleKeys]]:
    """Match the text encoder names to its profile: module path -> (name in the file, keys).

    Names the profile does not know (a layer past the end, `lora_te1_`...) are LoraKeyMismatch.
    """
    resolved, stray = _match(text_encoder.lora_by_kohya, scan.text_encoder_modules)
    unmatched = [key for name in stray for key in scan.text_encoder_modules[name].present()]
    unmatched += scan.text_encoder_unknown
    if unmatched:
        raise LoraKeyMismatch(
            message(
                path,
                "the text encoder part of this LoRA does not fit the text encoder of Anima, "
                f"{text_encoder.label}: "
                + count_phrase(
                    "key that matches no module", "keys that match no module", unmatched
                ),
                "Use a LoRA made for Anima. LoRAs trained on the text encoders of other models "
                "(Stable Diffusion, SDXL: lora_te1_, lora_te2_) or on another Qwen3 size "
                "cannot be used",
            )
        )
    return resolved


def _match(
    table: Mapping[str, LoraTarget], modules: Mapping[str, ModuleKeys]
) -> tuple[dict[str, tuple[str, ModuleKeys]], list[str]]:
    """(module path -> (name, keys) for the names in `table`, the names that are not in it)."""
    resolved: dict[str, tuple[str, ModuleKeys]] = {}
    stray: list[str] = []
    for name, keys in modules.items():
        target = table.get(name)
        if target is None:
            stray.append(name)
        else:
            resolved[target.module] = (name, keys)
    return resolved, stray


def _check_blocks(
    path: Path, profile: ArchProfile, table: Mapping[str, LoraTarget], names: list[str]
) -> None:
    """LoraBlockOutOfRange when unmatched names are Anima modules of blocks past the profile.

    A name counts only if it would match the table with a valid block index: `single_blocks_30`
    of a Flux LoRA is another model, not a block 30 of Anima.
    """
    indexes = []
    for name in names:
        match = None if _ADAPTER_NAME in name else _BLOCK_INDEX.search(name)
        if match is None or int(match.group(1)) < profile.block_count:
            continue
        probe = name[: match.start(1)] + "0" + name[match.end(1) :]
        if probe in table:
            indexes.append(int(match.group(1)))
    if indexes:
        raise LoraBlockOutOfRange(
            message(
                path,
                f"this is a LoRA for a larger Anima generation: it has modules in block "
                f"{max(indexes)}, but {profile.generation.label} has {profile.block_count} "
                f"blocks (0 to {profile.block_count - 1}), and this version cannot use it yet",
                "Wait for the support of that generation, or use a LoRA made for this model. "
                "Converting a LoRA between Anima generations will come in a later version "
                "of this app",
            ),
            max(indexes),
        )
