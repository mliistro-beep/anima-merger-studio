"""The arguments of `bake`: per-LoRA options that belong to the `--lora` before them.

`--strength`, `--weights` and `--source-blocks` apply to the most recent `--lora` and to no other:
each `--lora` opens a group, and the options that follow fill it. The groups are immutable
(`LoraGroup`); every option makes a new tuple of groups. An option before the first `--lora`, or
given twice for the same LoRA, is a usage error that says what to do (exit code 2). Only argparse
and the limit of LoRAs (a module without imports) are imported: this never loads torch or
pydantic.
"""

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from anima_merger.core.source_limits import MAX_BAKE_LORAS

GROUPS_DEST = "lora_groups"


@dataclass(frozen=True)
class LoraGroup:
    """One `--lora` and the options given after it; None means the option was not given."""

    path: Path
    strength: float | None = None
    weights: str | None = None
    source_blocks: int | None = None


def _finite_number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a finite number. Use a number such as 1 or 0.8 (a point is the "
            "decimal separator); a negative number subtracts the LoRA"
        )
    return value


class _LoraAction(argparse.Action):
    """`--lora FILE`: open a new group."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        groups: tuple[LoraGroup, ...] = getattr(namespace, self.dest)
        setattr(namespace, self.dest, (*groups, LoraGroup(Path(str(values)))))


_EXAMPLE_VALUES = {"strength": "0.8", "weights": "global=0.5", "source_blocks": "28"}


class _GroupOption(argparse.Action):
    """An option of the last group; `group_field` is the field of `LoraGroup` it sets."""

    def __init__(self, *args: Any, group_field: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._field = group_field

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        groups: tuple[LoraGroup, ...] = getattr(namespace, self.dest)
        option = option_string or self.option_strings[0]
        if not groups:
            parser.error(
                f"{option} comes before any --lora, so it belongs to no LoRA. Put {option} "
                f"after the --lora it belongs to, for example: --lora style.safetensors "
                f"{option} {_EXAMPLE_VALUES[self._field]}"
            )
        last = groups[-1]
        if getattr(last, self._field) is not None:
            parser.error(
                f"{option} was given twice for the LoRA {last.path.name!r}. Give it once per "
                f"--lora; if the second one is for another LoRA, put it after that LoRA's "
                f"--lora"
            )
        changes: dict[str, Any] = {self._field: values}
        setattr(namespace, self.dest, (*groups[:-1], replace(last, **changes)))


def add_lora_options(parser: argparse.ArgumentParser) -> None:
    """Add `--lora` and the per-LoRA options to the parser of `bake`."""
    parser.add_argument(
        "--lora",
        action=_LoraAction,
        dest=GROUPS_DEST,
        default=(),
        type=Path,
        metavar="FILE",
        help=f"a LoRA to bake into the checkpoint (only read). Repeat --lora for more (up to "
        f"{MAX_BAKE_LORAS}); they are applied in the order given. The three options below belong "
        "to the --lora they follow",
    )
    parser.add_argument(
        "--strength",
        action=_GroupOption,
        group_field="strength",
        dest=GROUPS_DEST,
        type=_finite_number,
        metavar="S",
        help="how strongly the --lora before it is applied (default 1); 0.5 is half, a negative "
        "number subtracts the LoRA",
    )
    parser.add_argument(
        "--weights",
        action=_GroupOption,
        group_field="weights",
        dest=GROUPS_DEST,
        metavar="TEXT",
        help="block weights of the --lora before it, as text (global=0.5, blocks.0-13=0.2) or a "
        "plain list; the same syntax as 'merge --weights'. Default global=1: every block fully",
    )
    parser.add_argument(
        "--source-blocks",
        action=_GroupOption,
        group_field="source_blocks",
        dest=GROUPS_DEST,
        type=int,
        metavar="N",
        help="the generation (28, 40 or 52 blocks) the --lora before it was made for, if you "
        "know it. Without it the stamp of the file is used, else the smallest generation that "
        "holds its blocks (a guess, said in the summary)",
    )


def lora_groups(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when no LoRA was given or there are too many."""
    count = len(getattr(args, GROUPS_DEST))
    if count == 0:
        parser.error("no LoRA was given. Add at least one: --lora FILE")
    if count > MAX_BAKE_LORAS:
        parser.error(
            f"{count} LoRAs were given, but a bake records at most {MAX_BAKE_LORAS}. Bake them "
            "in two steps (the result of the first is the checkpoint of the second), or remove "
            "some"
        )
