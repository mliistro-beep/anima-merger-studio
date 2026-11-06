"""The one check of the shapes of the down/up matrices of a LoRA module."""

from pathlib import Path

from anima_merger.core.lora_delta_errors import DAMAGED_ADVICE, InvalidLoraFactors
from anima_merger.core.messages import message


def check_factor_shapes(
    down: tuple[int, ...],
    up: tuple[int, ...],
    *,
    rank: int | None = None,
    path: Path | None = None,
    module: str | None = None,
) -> None:
    """Raise InvalidLoraFactors unless down [rank, in] and up [out, rank] are matrices.

    The ranks must agree, and equal `rank` when it is given. `path` and `module` only name the
    file and the module in the message.
    """
    owner = "the LoRA tensors" if module is None else f"the tensors of the module {module!r}"
    problem = None
    if len(down) != 2 or len(up) != 2:
        problem = f"{owner} must be matrices, not shapes {down} and {up}"
    elif down[0] != up[1]:
        problem = (
            f"the rank of the down matrix ({down[0]}) differs from the rank of the up matrix "
            f"({up[1]}) in {owner}"
        )
    elif rank is not None and down[0] != rank:
        problem = f"{owner} have rank {down[0]}, but the module was read with rank {rank}"
    if problem is None:
        return
    raise InvalidLoraFactors(
        f"{problem}. {DAMAGED_ADVICE}" if path is None else message(path, problem, DAMAGED_ADVICE)
    )
