"""What the grid script does that needs neither a GPU nor sd-scripts: its options, the options of
each cell in the form the loading and sampling code of the single-image script reads, the merge of
a cell, and the lists the script works from (texts to encode, LoRA files, the profile of a model).

Kept apart from `runtime_scripts/generate_grid.py`, which holds only the calls into torch and
sd-scripts, so that it is tested like the rest of the app.
"""

import argparse
import dataclasses
from collections.abc import Sequence

from anima_merger.core.messages import message
from anima_merger.preview.grid_job import GridJob, GridJobCell
from anima_merger.preview.lora_block_scale import scalings_of
from anima_merger.preview.merge_job import MergeJob, MergeJobError, SourceStamp, merge_job_of
from anima_merger.preview.request import GenerationRequest
from anima_merger.preview.script_run import Profile
from anima_merger.preview.vram_profile import KEPT_BLOCKS, MARGIN_MIB, RAM_MARGIN_MIB


def parse_grid_options(argv: Sequence[str]) -> argparse.Namespace:
    """The options of the script, as `preview/grid_command.py` builds them."""
    parser = argparse.ArgumentParser(prog="generate_grid", description="Make a grid of images.")
    for name in ("--sd_scripts", "--qwen3", "--vae", "--grid_job"):
        parser.add_argument(name, required=True)
    parser.add_argument("--profiles", required=True, help="JSON list of memory profiles")
    parser.add_argument("--margin_mib", type=int, default=MARGIN_MIB)
    parser.add_argument("--ram_margin_mib", type=int, default=RAM_MARGIN_MIB)
    return parser.parse_args(list(argv))


def parse_sheet_options(argv: Sequence[str]) -> argparse.Namespace:
    """The options of the script that only builds sheets."""
    parser = argparse.ArgumentParser(prog="make_sheet", description="Build the sheets of a grid.")
    parser.add_argument("--sheet_job", required=True)
    return parser.parse_args(list(argv))


def merge_job_for(job: GridJob, request: GenerationRequest) -> MergeJob | None:
    """The merge of `request` as the loading code reads it, with the stamps of its sources taken
    from the job; MergeJobError when a source was not stamped."""
    use = request.merge
    if use is None:
        return None
    known = {stamp.path: stamp for stamp in job.stamps}
    stamps = []
    for path in use.sources:
        stamp = known.get(path)
        if stamp is None:
            raise MergeJobError(
                message(path, "this model is not part of the grid", "Run the command again")
            )
        stamps.append(
            SourceStamp(
                device=stamp.device, inode=stamp.inode, size=stamp.size, mtime_ns=stamp.mtime_ns
            )
        )
    return merge_job_of(use, blocks=request.blocks, stamps=tuple(stamps))


def cell_options(base: argparse.Namespace, job: GridJob, cell: GridJobCell) -> argparse.Namespace:
    """`base` (the models and the memory options) with the values of `cell`, named as
    `runtime_scripts/generate.py` reads them."""
    request = cell.request
    return argparse.Namespace(
        **vars(base),
        number=cell.number,
        dit=str(request.checkpoint),
        blocks=request.blocks,
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        loras=tuple((str(lora.path), lora.strength) for lora in request.loras),
        block_scalings=scalings_of(request),
        steps=request.steps,
        cfg=request.cfg,
        flow_shift=request.flow_shift,
        seed=request.seed,
        sampler=request.sampler,
        output=str(cell.output),
        merge=merge_job_for(job, request),
        png_parameters=cell.png_parameters,
        png_settings=cell.png_settings,
    )


def distinct_texts(cells: Sequence[GridJobCell]) -> tuple[str, ...]:
    """Every prompt and negative prompt of `cells` once, in the order they are met: the text
    encoder reads each once."""
    seen: dict[str, None] = {}
    for cell in cells:
        seen.setdefault(cell.request.prompt)
        seen.setdefault(cell.request.negative_prompt)
    return tuple(seen)


def lora_files(cells: Sequence[GridJobCell]) -> tuple[str, ...]:
    """The LoRA files of `cells`, each once (the script reports on a file one time)."""
    seen: dict[str, None] = {}
    for cell in cells:
        for lora in cell.request.loras:
            seen.setdefault(str(lora.path))
    return tuple(seen)


def profile_for(profile: Profile, blocks: int) -> Profile:
    """`profile` for a model of `blocks` blocks: the blocks kept in RAM are those of this model
    (the profile of the grid was made for the model with the most blocks)."""
    if not profile.blocks_to_swap:
        return profile
    return dataclasses.replace(profile, blocks_to_swap=blocks - KEPT_BLOCKS)
