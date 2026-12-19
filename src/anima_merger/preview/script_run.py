"""What the generation script does that needs neither a GPU nor sd-scripts: reading its
options, choosing and trying the memory profiles, reporting on the LoRAs, naming the image.

Kept apart from `runtime_scripts/generate.py` so that it is tested like the rest of the app;
that script holds only the calls into torch and sd-scripts.

The script talks to the app through stdout, one line each (`Say`):
  INFO: <text>            free GPU memory and available RAM; a PEFT LoRA renamed
  PROFILE: <name>         a profile is being tried
  STEP: <done>/<total>    a sampling step finished
  MERGE: <done>/<total>   with a temporary merge (`--merge_job`), while the DiT loads: the bytes of
                          the merge made so far (the first pass of a cosine method counts too),
                          before the first STEP
  WARN: <text>            a profile ran out of memory, the next one follows; a LoRA part
                          that is not applied (text encoder, unknown keys)
  PARTIAL: created        this run created `<image>.partial` (and no other process did: it is
                          opened as a new file); the app may delete it if the run does not end
                          with the image named. A grid (`runtime_scripts/generate_grid.py`) makes
                          many and says which file: `PARTIAL: created <path of the .partial>`
  CELL: <number>/<total>  a grid: the cell with this number (from 1, of the whole grid) is about
                          to be sampled; `STEP` lines follow, then, when its group is done, its
                          `PARTIAL`, `KEPT` or `IMAGE` lines, one set for each cell
  KEPT: <path>            the image was made but its name was taken meanwhile: it stays in the
                          partial file at <path>, which the app must NOT delete (exit code 1)
  IMAGE: <path>           the image was saved
  ERROR: <text>           nothing was generated (exit code 1, or 3 when out of memory); a
                          temporary merge that fails (a source changed, a check of `merge`) ends
                          here too

Ported from Anima LoRA Studio (runtime_scripts/generate.py, lora_inputs.py).
"""

import argparse
import contextlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import BinaryIO

from anima_merger.core.io import SafetensorsHeaderError, read_header
from anima_merger.preview.lora_keys import lora_notes
from anima_merger.preview.profile_choice import (
    MemoryBudget,
    ProfileNeed,
    all_out_of_gpu_memory,
    lighter_skipped_for_ram,
    next_profile_warning,
    not_enough_memory,
    ram_unknown_warning,
    usable_profiles,
)
from anima_merger.preview.request import SAMPLERS
from anima_merger.preview.vram_profile import MARGIN_MIB, RAM_MARGIN_MIB

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_OUT_OF_MEMORY = 3
PARTIAL_SUFFIX = ".partial"

Say = Callable[[str, str], None]  # (kind, text)
Loras = tuple[tuple[str, float], ...]  # (file, strength), in order


@dataclass(frozen=True)
class Profile:
    """A memory profile as the app passes it: how to load the models, the image size, and the
    memory it is expected to take."""

    name: str
    vae_tiling: bool
    blocks_to_swap: int
    text_encoder_cpu: bool
    width: int
    height: int
    estimate_mib: int  # GPU memory
    ram_mib: int  # system RAM
    cpu_ram_mib: int  # system RAM when there is no CUDA GPU and the model stays in RAM


class ImageExists(Exception):
    """A file with the name of the image is already there; it was not replaced."""


class PartialExists(Exception):
    """Something already has the name of the partial file (a file, or a link planted there):
    it is left as it is and nothing is written."""


def create_partial(partial: Path) -> BinaryIO:
    """The partial file, opened for writing as a new private file that this call creates:
    PartialExists when the name is taken, by anything (a link is not followed)."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(partial, flags, 0o600)
    except FileExistsError:
        raise PartialExists(str(partial)) from None
    return os.fdopen(descriptor, "wb")


def _is_profile(entry: object) -> bool:
    kinds = {field.name: field.type for field in fields(Profile)}
    if not isinstance(entry, dict) or set(entry) != set(kinds):
        return False
    for name, kind in kinds.items():
        value = entry[name]
        if kind is bool and not isinstance(value, bool):
            return False
        if kind is str and not (isinstance(value, str) and value):
            return False
        if kind is int and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            return False
    return True


def parse_profiles(text: str) -> tuple[Profile, ...]:
    """The profiles of the `--profiles` JSON list; ValueError when it is not one."""
    try:
        entries = json.loads(text)
        if not isinstance(entries, list):
            raise TypeError("not a list")
        if not all(_is_profile(entry) for entry in entries):
            raise TypeError("an entry without the expected values")
        return tuple(Profile(**entry) for entry in entries)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"the memory profiles cannot be read ({exc})") from exc


def pair_loras(loras: Sequence[str], strengths: Sequence[float]) -> Loras:
    """(file, strength) in the given order; ValueError when the counts differ."""
    if len(loras) != len(strengths):
        raise ValueError(
            f"{len(loras)} --lora but {len(strengths)} --lora_multiplier: give one of each"
        )
    return tuple(zip(loras, strengths, strict=True))


def parse_options(argv: Sequence[str]) -> argparse.Namespace:
    """The options of the script, as `preview/command.py` builds them; `loras` holds the
    (file, strength) pairs."""
    parser = argparse.ArgumentParser(prog="generate", description="Generate one image with Anima.")
    for name in ("--sd_scripts", "--dit", "--qwen3", "--vae", "--output", "--prompt"):
        parser.add_argument(name, required=True)
    parser.add_argument("--blocks", type=int, required=True, help="block count of the DiT file")
    parser.add_argument("--negative_prompt", default="")
    # Repeated in pairs: --lora FILE --lora_multiplier STRENGTH for each LoRA, in order.
    parser.add_argument("--lora", action="append", default=[])
    parser.add_argument("--lora_multiplier", type=float, action="append", default=[])
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg", type=float, default=6.5)
    parser.add_argument("--flow_shift", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler", choices=SAMPLERS, default=SAMPLERS[0])
    parser.add_argument("--profiles", required=True, help="JSON list of memory profiles")
    parser.add_argument("--margin_mib", type=int, default=MARGIN_MIB)
    parser.add_argument("--ram_margin_mib", type=int, default=RAM_MARGIN_MIB)
    # Saved as text chunks of the PNG (preview/image_metadata.py).
    parser.add_argument("--png_parameters", default="")
    parser.add_argument("--png_settings", default="")
    # The merge of checkpoints made while the DiT loads: a JSON file of the app (merge_job.py).
    parser.add_argument("--merge_job", default=None, help="file with the merge to make")
    options = parser.parse_args(list(argv))
    options.merge = None  # the job read from --merge_job, set by the script once it is checked
    options.block_scalings = ()  # a grid sets the scalings of its cells (preview/grid_script.py)
    try:
        options.loras = pair_loras(options.lora, options.lora_multiplier)
    except ValueError as error:
        parser.error(str(error))
    return options


def memory_note(budget: MemoryBudget) -> str:
    """The INFO line with the memory the script found."""
    gpu = (
        f"{budget.free_vram_mib} MiB of GPU memory free"
        if budget.free_vram_mib is not None
        else "No CUDA GPU, using the CPU"
    )
    if budget.available_ram_mib is None:
        return f"{gpu}, system RAM unknown"
    return f"{gpu}, {budget.available_ram_mib} MiB of RAM available"


def try_profiles(
    profiles: Sequence[Profile],
    budget: MemoryBudget,
    attempt: Callable[[Profile], bool],
    say: Say,
    platform: str,
) -> int:
    """Try the profiles that fit `budget`, from the fastest, until one makes the image.

    `attempt(profile)` returns False when it ran out of GPU memory (and has freed what it
    held). RAM is read once, before loading anything: each profile's figure already counts
    what this process takes, so after an out-of-memory the starting value still applies.
    """
    on_cpu = budget.free_vram_mib is None
    needs = [
        ProfileNeed(profile.estimate_mib, profile.cpu_ram_mib if on_cpu else profile.ram_mib)
        for profile in profiles
    ]
    usable = [profiles[index] for index in usable_profiles(needs, budget)]
    if not usable:
        say("ERROR", not_enough_memory(needs, budget))
        return EXIT_OUT_OF_MEMORY
    say("INFO", memory_note(budget))
    ram_warning = ram_unknown_warning(platform) if budget.available_ram_mib is None else None
    if ram_warning is not None:
        say("WARN", ram_warning)
    for position, profile in enumerate(usable):
        say("PROFILE", profile.name)
        if attempt(profile):
            return EXIT_OK
        if position + 1 < len(usable):
            say("WARN", next_profile_warning(profile.name, usable[position + 1].name))
    skipped = [profiles[index].name for index in lighter_skipped_for_ram(needs, budget)]
    say("ERROR", all_out_of_gpu_memory(usable[-1].name, skipped, budget.available_ram_mib))
    return EXIT_OUT_OF_MEMORY


def report_loras(loras: Loras, say: Say) -> bool:
    """Say what will happen to each LoRA, from its header only; False when one cannot be read."""
    for path, _strength in loras:
        try:
            keys = list(read_header(path).tensors)
        except (OSError, SafetensorsHeaderError) as error:
            say("ERROR", f"The LoRA {path} cannot be read: {error}")
            return False
        for kind, text in lora_notes(Path(path).name, keys):
            say(kind, text)
    return True


def partial_path(dest: Path) -> Path:
    """Where the image is written before it gets its name."""
    return dest.with_name(dest.name + PARTIAL_SUFFIX)


def give_name(partial: Path, dest: Path) -> None:
    """Give the written file its name without ever replacing a file: ImageExists when the name
    is taken (the partial file is kept). A hard link fails on an existing name, which a rename
    would not do on every system."""
    try:
        os.link(partial, dest)
    except FileExistsError:
        raise ImageExists(str(dest)) from None
    except OSError:  # a file system without hard links
        if os.path.lexists(dest):
            raise ImageExists(str(dest)) from None
        # between the check and the rename another process could take the name: accepted
        # here, where the app alone writes into its folder of images
        os.rename(partial, dest)
        return
    with contextlib.suppress(OSError):
        os.unlink(partial)
