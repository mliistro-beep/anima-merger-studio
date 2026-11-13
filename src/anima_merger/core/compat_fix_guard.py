"""Turn a failure of the computer in the work on one module into a typed error (needs torch).

`computing` wraps ALL the work a conflict fix does on one module (the correction, the measure of
the pair before and after, the encoding), so the same failure has the same typed error wherever it
happens:

- `torch.linalg.LinAlgError` (a QR or an SVD that did not converge) is `FixMathFailed`;
- `MemoryError`, `torch.OutOfMemoryError` and a `RuntimeError` whose text holds one of the phrases
  of an allocator that failed (`ALLOCATION_FAILURES`) are `FixOutOfMemory`;
- any other `RuntimeError` propagates unchanged: it may be a bug of this app, and blaming the LoRA
  or the memory for it would send the user the wrong way.

The typed errors of the fix itself (`FixResultDamaged`) and the errors of the reader pass through.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import torch

from anima_merger.core.compat_fix_errors import FixMathFailed, FixOutOfMemory
from anima_merger.core.io import short_text
from anima_merger.core.messages import message

# Not in the type stubs of torch, so it is taken from the module's namespace; a RuntimeError
# subclass since torch 1.13.
_LINALG_ERROR: Final[type[Exception]] = vars(torch.linalg)["LinAlgError"]
# The texts torch and the allocators give for a failed allocation (lower case): CUDA and the
# caching allocator ("out of memory"), the CPU allocator ("DefaultCPUAllocator: not enough
# memory", "can't allocate memory").
ALLOCATION_FAILURES: Final = ("out of memory", "not enough memory", "can't allocate")


def _is_allocation_failure(error: RuntimeError) -> bool:
    text = str(error).lower()
    return any(phrase in text for phrase in ALLOCATION_FAILURES)


@contextmanager
def computing(path: Path, module: str) -> Iterator[None]:
    """Run the work on `module` of the LoRA at `path`; see the module text for the mapping."""
    try:
        yield
    except _LINALG_ERROR as error:
        raise _failed(path, module, error) from error
    except (MemoryError, torch.OutOfMemoryError) as error:
        raise _no_memory(path, module) from error
    except RuntimeError as error:
        if not _is_allocation_failure(error):
            raise
        raise _no_memory(path, module) from error


def _failed(path: Path, module: str, error: Exception) -> FixMathFailed:
    return FixMathFailed(
        message(
            path,
            f"could not compute the module {short_text(module)}: the linear algebra of the "
            f"computer failed ({short_text(str(error))})",
            "The factors of this module may hold values no normal LoRA has: check both LoRAs "
            "with the analyze command, or try another LoRA as the reference. Nothing was written",
        )
    )


def _no_memory(path: Path, module: str) -> FixOutOfMemory:
    return FixOutOfMemory(
        message(
            path,
            f"the computer ran out of memory while computing the module {short_text(module)}",
            "Close other programs and fix again, or use a reference of a lower rank. Nothing "
            "was written",
        )
    )
