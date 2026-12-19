"""What `generate --merge` finds out about the merge before it starts: the checkpoints are read
(headers only), the weights built for model A, and `merge`'s own checks run (`check_merge`), so
the same errors and warnings stop or warn here as in `merge`.

The model that comes out has the block count of A (the others have as many blocks or fewer, or
the checkpoints are refused); the LoRAs are checked against it. The merge is never written: the
script makes it in memory while the DiT loads (`preview/merge_source.py`).
"""

import argparse
import os
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.cli_generate_merge_text import ready_merge_command
from anima_merger.cli_op_format import finding_text
from anima_merger.core.arch import AnimaModel
from anima_merger.core.merge_ckpt import check_merge
from anima_merger.core.merge_request import MergeRequest
from anima_merger.core.safety_types import SafetyReport
from anima_merger.preview.memory_plan import MemoryPlan, memory_plan
from anima_merger.preview.merge_build import build_merge_request
from anima_merger.preview.request import GenerationRequest, MergeUse, merge_use
from anima_merger.preview.vram_profile import merge_ram_mib


@dataclass(frozen=True, eq=False)
class MergeSetup:
    """The merge as the core understands it: the values, model A, the request and what its
    checks found."""

    use: MergeUse
    model: AnimaModel
    request: MergeRequest
    report: SafetyReport

    @property
    def problems(self) -> tuple[str, ...]:
        return tuple(finding_text(finding) for finding in self.report.errors)

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(finding_text(finding) for finding in self.report.warnings)


def merge_values(args: argparse.Namespace) -> dict[str, object]:
    """The values of `MergeUse` from the command line, the paths made absolute."""
    return {
        "sources": tuple(Path(os.path.abspath(path)) for path in args.merge),
        "method": args.method,
        "weights": args.weights,
        "preset": args.preset,
        "random_seed": args.random_seed,
        "low": args.low,
        "high": args.high,
        "new_blocks": args.new_blocks,
    }


def prepare_merge(args: argparse.Namespace) -> MergeSetup:
    """Read the sources, build the weights and run the checks of `merge`; the typed errors of
    the files and of the weights go on (the message says what to do)."""
    return prepare_merge_use(merge_use(merge_values(args)))


def prepare_merge_use(use: MergeUse) -> MergeSetup:
    """The same for a merge that is already made of its values (a cell of a grid)."""
    model, request = build_merge_request(use)
    return MergeSetup(use, model, request, check_merge(request))


_RAM_SHORT = (
    "{base} The free RAM is not enough to merge the checkpoints while the model loads (the merge "
    "adds about {cost} MiB to what the image needs; without it the image would start). Close "
    "programs to free RAM, or save the merged model to a file with: {ready} and then run "
    "'anima-merger generate' with --model MERGED.safetensors (the name you gave) in place of "
    "--merge"
)
_UNUSUAL = (
    "'anima-merger merge' with the same sources, method and weights and --out MERGED.safetensors "
    "(the file name has unusual characters, so the command is not shown ready: type the names "
    "by hand)"
)


def memory_with_merge_advice(
    request: GenerationRequest,
    memory: MemoryPlan,
    free_vram_mib: int | None,
    available_ram_mib: int | None,
    extra_ram_mib: int = 0,
) -> MemoryPlan:
    """`memory` with, when only the merge makes the RAM fall short, the way to save the merged
    model instead (the ready `merge` line); any other shortage is left as it is.
    `extra_ram_mib` is the one `memory` was made with (the latents of a grid)."""
    use = request.merge
    if use is None or memory.problem is None:
        return memory
    without = request.model_copy(update={"merge": None})
    profile = memory_plan(without, free_vram_mib, available_ram_mib, extra_ram_mib).profile
    if profile is None:
        return memory
    ready = ready_merge_command(use) or _UNUSUAL
    cost = merge_ram_mib(profile, request.blocks, gpu=free_vram_mib is not None)
    problem = _RAM_SHORT.format(base=memory.problem, cost=cost, ready=ready)
    return replace(memory, problem=problem)
