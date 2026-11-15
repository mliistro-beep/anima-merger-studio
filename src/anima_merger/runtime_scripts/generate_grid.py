"""Make the images of a grid with Anima in one process, fitted to the free GPU memory.

Run as `python -m anima_merger.runtime_scripts.generate_grid` by the Python of the runtime venv,
with the file of the cells the app made (`preview/grid_job.py`). The pieces that load and sample
are those of `generate.py`; this module orders them so that the work is shared:

1. the text encoder is loaded once and reads every distinct prompt and negative prompt;
2. the cells are grouped by what they load (the checkpoint or merge, the LoRAs with their
   strengths: sd-scripts fuses them into the DiT weights while it loads), each group in the order
   of its first cell;
3. for each group the DiT is loaded once and every cell of the group is sampled, the latents kept
   on the CPU (a few MiB each), then the DiT is freed;
4. the VAE is loaded once (on the CPU, where it waits between groups) and each cell is decoded
   and saved as its own PNG with its own texts, as `generate` saves one.

The lines for the app are those of `script_run.py` plus `CELL: <number>/<total>` before the
sampling of a cell, `IMAGE: <path>` after each PNG is named, `PARTIAL: created <path>` for the
file of the cell being written, and `SHEET: <path>` for each summary sheet built at the end, when
every cell was made (`sheet_draw.py`). An interrupt during the sampling of a group loses the
latents of that group's cells (the written images stay). On a GPU out-of-memory the next,
lighter profile makes the cells that are not written yet.
"""

import os
import sys
from pathlib import Path
from typing import Any

import torch

from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.grid_cells import group_cells
from anima_merger.preview.grid_job import (
    GridJob,
    GridJobCell,
    read_grid_job_file,
    verify_grid_stamps,
)
from anima_merger.preview.grid_script import (
    cell_options,
    distinct_texts,
    lora_files,
    parse_grid_options,
    profile_for,
)
from anima_merger.preview.image_metadata import png_texts
from anima_merger.preview.merge_job import MergeJobError
from anima_merger.preview.profile_choice import MemoryBudget
from anima_merger.preview.script_run import (
    EXIT_FAILED,
    EXIT_OK,
    Profile,
    Say,
    parse_profiles,
    report_loras,
    try_profiles,
)
from anima_merger.runtime_scripts.generate import (
    MAX_ERROR_CHARS,
    cross_attention,
    encode_texts,
    free,
    free_mib,
    guarded_run,
    inference_args,
    load_dit,
    load_vae,
    sample,
    save,
    say,
    set_strategies,
    system_ram_mib,
)
from anima_merger.runtime_scripts.sheet_draw import build_sheets


class GridState:
    """What the run has done, kept across the attempts with each memory profile: the numbers of
    the cells written, and the image being saved (for the message of a failure). State by nature,
    like a widget."""

    def __init__(self, done: set[int]) -> None:
        self.done = done
        self.current = ""


def _sample_group(  # noqa: PLR0913 - the shared pieces of one group
    ami: Any,
    options: Any,
    job: GridJob,
    group: tuple[GridJobCell, ...],
    profile: Profile,
    embeds: dict[str, list[torch.Tensor]],
    device: torch.device,
) -> list[tuple[GridJobCell, torch.Tensor]]:
    """Load the model of the group once, sample every cell with it and return their latents on
    the CPU; the model is freed before this returns."""
    first = group[0].request
    verify_grid_stamps(
        job, first.model_files
    )  # still the files of the start, right before the load
    shaped = profile_for(profile, first.blocks)
    first_options = cell_options(options, job, group[0])
    dit = load_dit(ami, inference_args(ami, first_options, shaped), first_options, shaped, device)
    conds: dict[str, torch.Tensor] = {}
    made = []
    for cell in group:
        say("CELL", f"{cell.number}/{job.total}")
        for text in (cell.request.prompt, cell.request.negative_prompt):
            if text not in conds:
                conds[text] = cross_attention(dit, embeds[text], device)
        pair = (conds[cell.request.prompt], conds[cell.request.negative_prompt])
        latents = sample(ami, dit, cell_options(options, job, cell), shaped, pair, device)
        made.append((cell, latents.cpu()))
    del dit, conds
    free(device)
    return made


def make_cells(
    ami: Any,
    options: Any,
    job: GridJob,
    profile: Profile,
    device: torch.device,
    state: GridState,
) -> None:
    """One attempt with `profile`: the cells that are not written yet (`state.done`)."""
    pending = [cell for cell in job.cells if cell.number not in state.done]
    if not pending:
        return
    args = inference_args(ami, cell_options(options, job, pending[0]), profile)
    embeds = encode_texts(ami, args, device, distinct_texts(pending))
    vae = None
    for group in group_cells(pending, lambda cell: cell.request):
        latents = _sample_group(ami, options, job, group, profile, embeds, device)
        if vae is None:
            vae = load_vae(args, profile)
        for cell, latent in latents:
            state.current = str(cell.output)
            texts = png_texts(cell.png_parameters, cell.png_settings)
            save(
                ami.decode_latent(vae, latent, device), Path(cell.output), texts, name_partial=True
            )
            state.done.add(cell.number)
            say("IMAGE", state.current)
    del vae
    free(device)


def run(
    ami: Any, options: Any, job: GridJob, profiles: tuple[Profile, ...], state: GridState
) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    budget = MemoryBudget(
        free_vram_mib=free_mib(device),
        vram_margin_mib=options.margin_mib,
        available_ram_mib=system_ram_mib(),
        ram_margin_mib=options.ram_margin_mib,
    )
    set_strategies(options)

    def attempt(profile: Profile) -> bool:
        failed = False
        try:
            make_cells(ami, options, job, profile, device, state)
        except torch.OutOfMemoryError:
            failed = True
        if failed:
            free(device)  # outside the except block, so the error's tensors can be released
            return False
        return True

    return try_profiles(profiles, budget, attempt, say, sys.platform)


def _say_error(error: AnimaMergerError) -> None:
    say("ERROR", " ".join(str(error).split())[:MAX_ERROR_CHARS])


def _checked_job(options: Any) -> GridJob | None:
    """The job of the app, read as untrusted data; None (the error said) when it cannot be used
    or an image of it already has its name. Done before anything is loaded."""
    try:
        job = read_grid_job_file(options.grid_job)
    except MergeJobError as error:
        _say_error(error)
        return None
    for cell in job.cells:
        if os.path.lexists(cell.output):
            say("ERROR", f"There is already a file named {cell.output}: it was not replaced.")
            return None
    return job


def finish(job: GridJob, code: int, say_line: Say) -> int:
    """The exit code of the run: `code`, unless every cell was made and the job holds sheets,
    which are then built (their error, if any, makes the code 1; the cells stay)."""
    if code != EXIT_OK or job.sheets is None:
        return code
    return build_sheets(job.sheets, say_line)


def main() -> int:
    options = parse_grid_options(sys.argv[1:])
    try:
        profiles = parse_profiles(options.profiles)
    except ValueError as error:
        say("ERROR", str(error))
        return EXIT_FAILED
    if not profiles:
        say("ERROR", "No memory profile given.")
        return EXIT_FAILED
    job = _checked_job(options)
    if job is None or not report_loras(tuple((f, 1.0) for f in lora_files(job.cells)), say):
        return EXIT_FAILED
    sys.path.insert(0, options.sd_scripts)
    import anima_minimal_inference as ami  # type: ignore[import-not-found]

    state = GridState(set())
    code = guarded_run(
        lambda: run(ami, options, job, profiles, state),
        output=lambda: state.current,
        merging=any(cell.request.merge is not None for cell in job.cells),
    )
    return finish(job, code, say)


if __name__ == "__main__":
    sys.exit(main())
