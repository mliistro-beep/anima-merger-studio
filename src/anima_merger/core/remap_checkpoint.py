"""Checkpoints: change the key prefix (`net.` or `model.diffusion_model.`), and refuse to remap.

`convert_checkpoint_prefix` only renames: every tensor is copied byte for byte, in the order of
the source, with its dtype. All the names come from `detect_anima` (the canonical key of every
tensor, opaque groups and buffers included), so a group is never renamed differently from the
rest. Needs torch (through `core.remap_write`).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from anima_merger.core.arch import (
    GENERATIONS,
    PREFIXES,
    AnimaModel,
    add_prefix,
    build_profile,
    detect_anima,
    manifest_between,
)
from anima_merger.core.io import SafetensorsHeader, refuse_scaled_fp8, short_text
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.messages import message
from anima_merger.core.precision import LEGACY_HASH_KEY, without_hashes
from anima_merger.core.remap_errors import (
    CheckpointRemapNotSupported,
    NothingToRemap,
    UnknownPrefix,
)
from anima_merger.core.remap_write import write_renamed
from anima_merger.core.safety_types import Finding, messages


@dataclass(frozen=True)
class PrefixResult:
    """The file written, the prefixes it went between, and what the user has to be told."""

    path: Path
    findings: tuple[Finding, ...]
    source_prefix: str
    target_prefix: str

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


def convert_checkpoint_prefix(
    header: SafetensorsHeader,
    dest: str | Path,
    target_prefix: str,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> PrefixResult:
    """Write the checkpoint of `header` to the new file `dest` with `target_prefix`.

    Refused before anything is written: a ComfyUI "fp8 scaled" file (ScaledFp8File, first), a
    file that is not an Anima checkpoint of a supported generation (the errors of
    `detect_anima`, LoraNotCheckpoint for a LoRA), a prefix that is not one of `PREFIXES`
    (UnknownPrefix) and the prefix the file already has (NothingToRemap). The metadata is kept
    except `sshs_legacy_hash`, which covers the header; the sd-scripts hashes of the data stay
    true because the bytes and their order are the same. `protected` and the source itself can
    not be the destination; `progress`, `cancel` and the errors of the writer and the reader are
    those of `core.io_write.write_safetensors`. Nothing is left behind on failure.
    """
    refuse_scaled_fp8(header)
    model = detect_anima(header)
    _check_prefixes(header.path, model.prefix, target_prefix)
    names = {key: add_prefix(info.canonical, target_prefix) for key, info in model.keys.items()}
    written = write_renamed(
        header,
        names,
        dest,
        metadata=without_hashes(header.metadata, [LEGACY_HASH_KEY]),
        protected=protected,
        progress=progress,
        cancel=cancel,
    )
    return PrefixResult(written, (), model.prefix, target_prefix)


def _check_prefixes(path: Path, current: str, target: str) -> None:
    known = " or ".join(repr(prefix) for prefix in PREFIXES)
    if target not in PREFIXES:
        raise UnknownPrefix(
            message(
                path,
                f"{short_text(target)} is not a prefix this app writes ({known})",
                "Choose one of those two prefixes",
            )
        )
    if target == current:
        raise NothingToRemap(
            message(
                path,
                f"this checkpoint already uses the prefix {target!r}",
                "There is nothing to do: use the file as it is, or choose the other prefix",
            )
        )


def remap_checkpoint(
    header: SafetensorsHeader,
    dest: str | Path,
    target_blocks: int,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> NoReturn:
    """Always refuse: a checkpoint alone is never remapped to more blocks.

    The signature is the one of the other operations so a caller can offer it and show the
    refusal. First the usual checks run (the errors of `detect_anima`, UnknownBlockCount,
    CannotRemapDown for fewer blocks, NothingToRemap for the same count); then
    CheckpointRemapNotSupported says why and what to do. Nothing is ever written.
    """
    model = detect_anima(header)
    manifest_between(model.block_count, target_blocks)  # CannotRemapDown, UnknownBlockCount
    if target_blocks == model.block_count:
        raise NothingToRemap(
            message(
                header.path,
                f"this checkpoint already has {target_blocks} blocks",
                "There is nothing to do: use the file as it is, or choose a larger target",
            )
        )
    raise CheckpointRemapNotSupported(_refusal(header.path, model, target_blocks))


def _refusal(path: Path, model: AnimaModel, target_blocks: int) -> str:
    target = build_profile(GENERATIONS[target_blocks])
    lacking = [g for g in target.preserved_groups if g not in model.profile.preserved_groups]
    extra = (
        f"; the {target_blocks}-block layout also has {', '.join(lacking)}, which this "
        f"{model.block_count}-block file lacks, and the app cannot invent it"
        if lacking
        else ""
    )
    return message(
        path,
        f"a checkpoint of {model.block_count} blocks is not remapped to {target_blocks} blocks "
        "on its own: the new blocks would only be copies of old ones, and a model with copies "
        f"is not a real {target_blocks}-block model{extra}",
        "Merge it with a larger model instead (put the larger checkpoint first, as model A): "
        "the merge brings the new blocks and the rest of the larger layout, and the blocks of "
        "this file are placed where the larger model keeps them",
    )
