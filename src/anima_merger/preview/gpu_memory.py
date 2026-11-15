"""The free memory of a graphics card, from `nvidia-smi` (the way `bootstrap/hardware.py` asks
for the list of the cards). Standard library only: the numbers are read before anything is
loaded, so the answer is the memory as it is now, with Krita or a browser already using some."""

import os
import subprocess  # nosec B404 - nvidia-smi is asked for the free memory
from collections.abc import Mapping

from anima_merger.bootstrap.hardware import (
    NVIDIA_SMI_TIMEOUT_S,
    Runner,
    Which,
    small_number,
)
from anima_merger.bootstrap.tools import which_absolute

NVIDIA_SMI_FREE = (
    "nvidia-smi",
    "--query-gpu=index,memory.free",
    "--format=csv,noheader,nounits",
)
FIRST_GPU = 0


def parse_free_memory(stdout: str) -> Mapping[int, int]:
    """Free MiB by card index from the rows `index, MiB`; rows that are not so are left out."""
    free: dict[int, int] = {}
    for row in stdout.splitlines():
        index, _, memory = row.partition(",")
        number, mib = small_number(index), small_number(memory)
        if number is not None and mib is not None:
            free[number] = mib
    return free


def free_gpu_mib(
    index: int | None, which: Which = which_absolute, run: Runner = subprocess.run
) -> int | None:
    """The free MiB of card `index` (the first one when None), or None when nvidia-smi is
    missing, does not answer or does not know that card."""
    program = which(NVIDIA_SMI_FREE[0])
    if program is None:
        return None
    try:
        result = run(
            [os.path.abspath(program), *NVIDIA_SMI_FREE[1:]],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=NVIDIA_SMI_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return parse_free_memory(result.stdout).get(FIRST_GPU if index is None else index)
