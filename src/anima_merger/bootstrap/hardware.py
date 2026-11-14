"""What the machine has for the previews: NVIDIA cards, their memory, free disk space.

Standard library only. Nothing here stops the installation except too little disk space for the
big download: merging and analysis work without a graphics card, so a missing one is a warning.
"""

import os
import shutil
import subprocess  # nosec B404 - nvidia-smi is asked for the list of the cards
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anima_merger.bootstrap.runner import clean_line
from anima_merger.bootstrap.tools import which_absolute
from anima_merger.core.messages import message

# The venv of the runtime takes about 6 GB; the rest is room for pip while it installs.
MIN_FREE_BYTES = 12_000_000_000
# Peak use in the real runs of M3.0: 5.7 GB with 28 blocks, 6.6 GB with 40.
MIN_VRAM_MIB = 6000
NVIDIA_SMI_COMMAND = (
    "nvidia-smi",
    "--query-gpu=index,name,memory.total",
    "--format=csv,noheader,nounits",
)
NVIDIA_SMI_TIMEOUT_S = 10

_GIGABYTE = 1_000_000_000
_MIB_PER_GB = 1024
_MAX_DIGITS = 9

Which = Callable[[str], str | None]
Runner = Callable[..., "subprocess.CompletedProcess[Any]"]


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str  # already safe to show
    vram_mib: int | None  # None: the driver did not say


@dataclass(frozen=True)
class Hardware:
    gpus: tuple[Gpu, ...] | None  # None: not known (nvidia-smi missing or failed)
    free_bytes: int | None  # on the disk of the data folder; None: not known


def parse_nvidia_smi(stdout: str) -> tuple[Gpu, ...]:
    """The cards in the rows `index, name, memory in MiB`; rows that are not so are left out.
    A name may hold commas; a memory that is not a number (`[N/A]`) is not known."""
    cards = []
    for row in stdout.splitlines():
        index, _, rest = row.partition(",")
        name, _, memory = rest.rpartition(",")
        number = _small_number(index)
        if number is None or not name.strip():
            continue
        cards.append(Gpu(number, clean_line(name.strip()), _small_number(memory)))
    return tuple(cards)


def _small_number(text: str) -> int | None:
    """`text` as a number of a few plain digits, or None: never an error, whatever is printed."""
    digits = text.strip()
    if not (digits.isascii() and digits.isdecimal() and len(digits) <= _MAX_DIGITS):
        return None
    return int(digits)


def detect_gpus(
    which: Which = which_absolute, run: Runner = subprocess.run
) -> tuple[Gpu, ...] | None:
    """The NVIDIA cards, or None when nvidia-smi is missing or does not answer."""
    program = which(NVIDIA_SMI_COMMAND[0])
    if program is None:
        return None
    try:
        result = run(
            [os.path.abspath(program), *NVIDIA_SMI_COMMAND[1:]],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=NVIDIA_SMI_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_nvidia_smi(result.stdout) if result.returncode == 0 else None


def free_space(folder: Path) -> int | None:
    """The free bytes where `folder` is, or will be created; None when it cannot be measured."""
    try:
        existing = next(part for part in (folder, *folder.parents) if part.exists())
        return shutil.disk_usage(existing).free
    except (OSError, StopIteration):  # no part of the path exists: a drive that is not there
        return None


def detect_hardware(
    data_dir: Path, which: Which = which_absolute, run: Runner = subprocess.run
) -> Hardware:
    return Hardware(detect_gpus(which, run), free_space(data_dir))


def _gigabytes(size: int) -> str:
    return f"{size / _GIGABYTE:.1f} GB"


def _memory(gpu: Gpu) -> str:
    if gpu.vram_mib is None:
        return "memory not known"
    return f"{gpu.vram_mib / _MIB_PER_GB:.1f} GB of memory"


def hardware_problems(hardware: Hardware, data_dir: Path, *, big_install: bool) -> tuple[str, ...]:
    """What must stop the installation: too little space for torch and its libraries."""
    free = hardware.free_bytes
    if not big_install or free is None or free >= MIN_FREE_BYTES:
        return ()
    return (
        message(
            data_dir,
            f"the installation needs about {_gigabytes(MIN_FREE_BYTES)} of disk space, and "
            f"only {_gigabytes(free)} are free here",
            "Free some space, or choose a data folder on another disk",
        ),
    )


def hardware_warnings(hardware: Hardware) -> tuple[str, ...]:
    """What the user should know before a download of several GB."""
    if not hardware.gpus:
        return (
            "No NVIDIA graphics card was found. The installation downloads several GB that "
            "only the previews need: merging, analysis and the other commands work without "
            "it, and the previews will not work until a card and its driver are there.",
        )
    sizes = [gpu.vram_mib for gpu in hardware.gpus]
    if any(size is None or size >= MIN_VRAM_MIB for size in sizes):
        return ()  # one card large enough, or one whose memory is not known, is enough
    best = max(hardware.gpus, key=lambda gpu: gpu.vram_mib or 0)
    return (
        f"The graphics card {best.name} has {_memory(best)}: "
        "the previews may not fit (a 1024x1024 image used about 6 GB in our runs).",
    )


def hardware_lines(hardware: Hardware) -> list[str]:
    """Two aligned lines for `setup --check`."""
    if hardware.gpus is None:
        cards = "not known (nvidia-smi was not found or did not answer)"
    elif not hardware.gpus:
        cards = "none found"
    else:
        cards = "; ".join(f"{gpu.index}: {gpu.name}, {_memory(gpu)}" for gpu in hardware.gpus)
    free = "not known" if hardware.free_bytes is None else _gigabytes(hardware.free_bytes)
    return [f"Graphics card: {cards}", f"Free space:    {free}"]


def platform_warnings(platform: str) -> tuple[str, ...]:
    """`platform` as in `sys.platform`."""
    if platform.startswith("linux"):
        return ()
    return (
        "The automatic installation has been tried only on Linux with an NVIDIA card. On this "
        "system it may fail or install a torch that cannot use the graphics card.",
    )
