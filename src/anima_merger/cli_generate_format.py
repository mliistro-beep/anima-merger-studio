"""The lines `generate` prints, built as plain strings (no printing, no I/O).

Everything that comes from a file or from the user goes through `safe_text` first.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import format_size, safe_text
from anima_merger.cli_generate_loras import describe_lora
from anima_merger.cli_generate_merge_text import merge_lines
from anima_merger.cli_generate_models import status_line
from anima_merger.cli_generate_plan import Plan
from anima_merger.preview.memory_plan import GPU_ADVICE, MemoryPlan
from anima_merger.preview.profile_choice import FREE_RAM_ADVICE
from anima_merger.preview.run_process import RunResult
from anima_merger.preview.script_run import EXIT_OUT_OF_MEMORY
from anima_merger.preview.vram_profile import GenerationProfile, merge_ram_mib

CANCELLED = "Generation cancelled; nothing was written."
KEPT_IMAGE = (
    "The image was made, but a file named {output} appeared meanwhile and was not replaced. "
    "The image is kept as {partial} (it was not deleted): rename that file to a .png name of "
    "your choice to keep it, or run again with another --out"
)
CANCELLED_KEPT = (
    "Generation cancelled, but the image was already made and could not take its name: it is "
    "kept as {partial} (it was not deleted). Rename that file to a .png name of your choice to "
    "keep it"
)
CANCELLED_AFTER_IMAGE = "Generation cancelled after the image was written: {path}"
NOT_STARTED = "The image was not made because of the problems above. Nothing was started"
CHECK_OK = (
    "An image could be made with what is above (the memory is the free memory now, and another "
    "program may take it). Nothing was hashed, written or started (--check)."
)
CHECK_FAILED = (
    "The image cannot be made yet: {count} {noun} above. Nothing was hashed, written or started "
    "(--check)."
)
# How sure the memory figures are, by block count (the measures are in preview/vram_profile.py):
# 52 blocks were measured with the standard profile only.
_ESTIMATE_LABELS = {28: "certo", 40: "probabile"}
_STANDARD_LABELS = {**_ESTIMATE_LABELS, 52: "probabile"}
_ESTIMATE_UNVERIFIED = "da verificare su Anima"
_MAX_TAIL_CHARS = 600
_WARNING = "WARN"
NO_GPU = (
    "warning: no usable GPU was found (nvidia-smi is missing, does not answer or does not list "
    "the card of 'gpu_index' in the settings), so the image would be made on the CPU, which is "
    "very slow: hours (probabile). That no GPU was found is certo. Check that the GPU driver is "
    "installed and the 'gpu_index' in the settings"
)
_SIGNAL_EXIT = "The generation script was stopped by signal {number} before saving the image{why}"


def _estimate_label(profile: GenerationProfile, blocks: int, *, gpu: bool) -> str:
    labels = _ESTIMATE_LABELS if profile.swaps_blocks or not gpu else _STANDARD_LABELS
    return labels.get(blocks, _ESTIMATE_UNVERIFIED)


def _mib(value: int | None) -> str:
    return "not known" if value is None else f"{value} MiB"


def memory_line(memory: MemoryPlan, blocks: int, *, merging: bool = False) -> str:
    """The memory profile that would be chosen and what it needs against what is free now;
    when a merge adds RAM to the profile, the line says how much of it."""
    if memory.profile is None or memory.need is None:
        return "Memory profile: none fits the memory that is free now"
    gpu = memory.budget.free_vram_mib is not None
    added = merge_ram_mib(memory.profile, blocks, gpu=gpu) if merging else 0
    merge = f", of which about {added} MiB for the merge" if added else ""
    label = _estimate_label(memory.profile, blocks, gpu=gpu)
    return (
        f"Memory profile: {memory.profile.name} ({memory.profile.label}); it needs about "
        f"{memory.need.vram_mib} MiB of GPU memory and {memory.need.ram_mib} MiB of RAM "
        f"({label}){merge}; free now: GPU {_mib(memory.budget.free_vram_mib)}, "
        f"RAM {_mib(memory.budget.available_ram_mib)}"
    )


def _checkpoint_lines(plan: Plan) -> list[str]:
    request = plan.request
    if plan.merge is not None and request.merge is not None:
        return merge_lines(
            plan.merge.request, plan.model, request.merge, valid=not plan.merge.problems
        )
    return [
        f"Checkpoint: {safe_text(request.checkpoint.name)} "
        f"({plan.model.generation}, {request.blocks} blocks)"
    ]


def summary_lines(plan: Plan) -> list[str]:
    """What was understood: the checkpoint, the LoRAs, the models, the values, the destination
    and the memory profile."""
    request = plan.request
    lines = _checkpoint_lines(plan)
    lines += [
        describe_lora(lora) if lora.problem is None else f"LoRA {lora.number}: not usable"
        for lora in plan.loras
    ]
    lines += [status_line(plan.text_encoder), status_line(plan.vae)]
    lines.append(
        f"Image: {request.width}x{request.height}, {request.steps} steps, CFG {request.cfg:g}, "
        f"sampler {request.sampler}, flow shift {request.flow_shift:g}, seed {request.seed}"
    )
    if plan.output is not None:
        lines.append(f"Output: {safe_text(str(plan.output))}")
    lines.append(memory_line(plan.memory, request.blocks, merging=request.merge is not None))
    return lines


def note_lines(plan: Plan) -> list[str]:
    """The warnings: no usable GPU, and the parts of the LoRAs that are not applied (the script
    says the same; the app says it first, and the script's own lines are not repeated)."""
    lines = [
        f"warning: {safe_text(text)} (certo)"
        for lora in plan.loras
        for kind, text in lora.notes
        if lora.problem is None and kind == _WARNING
    ]
    merge = [f"warning: {text}" for text in (() if plan.merge is None else plan.merge.warnings)]
    lines = [*merge, *lines]
    return [*lines, NO_GPU] if plan.memory.budget.free_vram_mib is None else lines


def check_summary(problems: int) -> str:
    """The last line of `--check`."""
    if not problems:
        return CHECK_OK
    return CHECK_FAILED.format(count=problems, noun="problem" if problems == 1 else "problems")


def written_image_line(path: Path, size: int | None) -> str:
    return f"Image written: {safe_text(str(path))} ({format_size(size)})"


def _tail_text(tail: Sequence[str]) -> str:
    text = " | ".join(safe_text(line) for line in tail)
    return text if len(text) <= _MAX_TAIL_CHARS else "..." + text[-_MAX_TAIL_CHARS:]


def failure_message(result: RunResult, written: bool) -> str:
    """What to tell the user when the script ended without making the image: what it reported,
    or what it printed last. `written` is whether a file with the image's name exists."""
    if result.problems:
        text = " ".join(safe_text(problem) for problem in result.problems)
        out_of_memory = result.exit_code == EXIT_OUT_OF_MEMORY
        return text + GPU_ADVICE if out_of_memory and FREE_RAM_ADVICE not in text else text
    last = f". Its last lines: {_tail_text(result.tail)}" if result.tail else ""
    if result.exit_code < 0:
        why = " (the system may have run out of memory: close other programs and try again)"
        return _SIGNAL_EXIT.format(number=-result.exit_code, why=why) + last
    if result.exit_code == 0 and not written:
        return f"The generation script ended without saying that the image was saved{last}"
    return (
        f"The generation script ended with exit code {result.exit_code} without saying why{last}. "
        "Run 'anima-merger setup --check' to look at the runtime"
    )
