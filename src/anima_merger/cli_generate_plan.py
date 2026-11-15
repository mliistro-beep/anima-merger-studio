"""What `generate` finds out before it starts anything, shared by a run and by `--check`.

Order: the settings and the data folder, the checkpoint (its block count is read from its
header), the request (the values and their limits), each LoRA against the checkpoint, the text
encoder and the VAE, the runtime, the destination, and the memory profile for the memory that is
free now. What cannot be used is collected as `problems` (each says what to do) so that one run
of `--check` lists everything; a file that is not an Anima checkpoint, or values out of their
limits, stop at once with their own typed error.

The runtime check compares the version of the app installed in the venv with this one. At the
same version a changed source folder is not noticed: `setup --reinstall-app` installs it again.

With `--merge` the checkpoint is the merge of the given files, made in memory by the script: the
sources are read and checked like `merge` does (`cli_generate_merge`), model A gives the block
count the LoRAs are checked against, and the memory plan counts the RAM the merge adds.
"""

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import anima_merger
from anima_merger.bootstrap.plan import install_pending
from anima_merger.cli_generate_context import Context, load_context
from anima_merger.cli_generate_loras import LoraPlan, inspect_loras
from anima_merger.cli_generate_merge import (
    MergeSetup,
    memory_with_merge_advice,
    prepare_merge,
)
from anima_merger.cli_generate_models import ModelStatus, model_problem, model_statuses
from anima_merger.cli_generate_output import Clock, resolve_output
from anima_merger.cli_lora_groups import GROUPS_DEST, LoraGroup
from anima_merger.core.arch import AnimaModel, detect_anima
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header, refuse_scaled_fp8
from anima_merger.preview.gpu_memory import free_gpu_mib
from anima_merger.preview.memory_plan import MemoryPlan, memory_plan, system_ram_mib
from anima_merger.preview.request import GenerationRequest, generation_request

SETUP_ADVICE = (
    "The runtime that makes the images is not installed, or is not of this version of the app. "
    "Run 'anima-merger setup' to install it"
)
# option name of the command line -> key of the request
_VALUE_OPTIONS = {
    "prompt": "prompt",
    "negative": "negative_prompt",
    "width": "width",
    "height": "height",
    "steps": "steps",
    "cfg": "cfg",
    "seed": "seed",
    "sampler": "sampler",
    "flow_shift": "flow_shift",
}


@dataclass(frozen=True)
class Hooks:
    """What a run asks the outside world, replaced in the tests."""

    clock: Clock = datetime.now
    free_gpu_mib: Callable[[int | None], int | None] = free_gpu_mib
    available_ram_mib: Callable[[], int | None] = system_ram_mib


@dataclass(frozen=True)
class Plan:
    context: Context
    model: AnimaModel
    request: GenerationRequest
    loras: tuple[LoraPlan, ...]
    text_encoder: ModelStatus
    vae: ModelStatus
    output: Path | None  # None when no destination can be used
    memory: MemoryPlan
    problems: tuple[str, ...]
    merge: MergeSetup | None = None  # the temporary merge, when --merge was given

    @property
    def files(self) -> tuple[Path, Path, Path]:
        """The text encoder, the VAE and the image: all there when there are no problems."""
        encoder, vae, output = self.text_encoder.path, self.vae.path, self.output
        if encoder is None or vae is None or output is None:
            raise AssertionError("a plan with problems has no files")  # pragma: no cover
        return encoder, vae, output


def _app_source() -> Path:
    """The folder with the app's pyproject.toml when the app runs from its own folder."""
    return Path(anima_merger.__file__).resolve().parents[2]


def _lora_values(groups: tuple[LoraGroup, ...]) -> list[dict[str, object]]:
    return [
        {
            "path": Path(os.path.abspath(group.path)),
            **({} if group.strength is None else {"strength": group.strength}),
        }
        for group in groups
    ]


def _values(
    args: argparse.Namespace, model: AnimaModel, merge: MergeSetup | None
) -> dict[str, object]:
    """The values for `generation_request`: those given on the command line (a value that was
    not given is left to the defaults of the request), the paths made absolute, and the block
    count read from the checkpoint (with a merge, that of model A, which is the checkpoint)."""
    given = {key: getattr(args, option) for option, key in _VALUE_OPTIONS.items()}
    return {
        **{key: value for key, value in given.items() if value is not None},
        "checkpoint": Path(os.path.abspath(args.merge[0] if merge is not None else args.model)),
        "blocks": model.block_count,
        "loras": _lora_values(getattr(args, GROUPS_DEST)),
        **({"merge": merge.use} if merge is not None else {}),
    }


def output_stem(request: GenerationRequest) -> str:
    """The model part of the name of the image: that of the checkpoint, `merge_` and that of
    model A for a merge."""
    stem = request.checkpoint.stem
    return stem if request.merge is None else f"merge_{stem}"


Destination = Callable[
    [argparse.Namespace, Context, GenerationRequest, Hooks], tuple[Path | None, str | None]
]


def _output(
    args: argparse.Namespace, context: Context, request: GenerationRequest, hooks: Hooks
) -> tuple[Path | None, str | None]:
    try:
        output = resolve_output(
            args.out,
            context.settings,
            context.paths,
            output_stem(request),
            request.seed,
            hooks.clock,
        )
    except AnimaMergerError as exc:
        return None, str(exc)
    return output, None


def _problems(
    loras: tuple[LoraPlan, ...],
    models: tuple[ModelStatus, ModelStatus],
    runtime_pending: bool,
    output_problem: str | None,
    memory: MemoryPlan,
    merge: MergeSetup | None,
) -> tuple[str, ...]:
    found: list[str | None] = list(() if merge is None else merge.problems)
    found += [lora.problem for lora in loras]
    found += [model_problem(status) for status in models]
    found.append(SETUP_ADVICE if runtime_pending else None)
    found += [output_problem, memory.problem]
    return tuple(text for text in found if text is not None)


def _checkpoint(args: argparse.Namespace) -> tuple[AnimaModel, MergeSetup | None]:
    """The checkpoint of the image and, with --merge, the merge (model A is the checkpoint)."""
    if args.merge is not None:
        merge = prepare_merge(args)
        return merge.model, merge
    header = read_header(args.model)
    refuse_scaled_fp8(header)
    return detect_anima(header), None


def make_plan(args: argparse.Namespace, hooks: Hooks, destination: Destination = _output) -> Plan:
    """Everything the run needs, and what is wrong; the typed errors of the checkpoint and of
    the values go on. `destination` says where the result goes (the image, for `grid` its
    folder): the path, or why none can be used."""
    context = load_context()
    model, merge = _checkpoint(args)
    request = generation_request(_values(args, model, merge))
    loras = inspect_loras(getattr(args, GROUPS_DEST), model.block_count)
    text_encoder, vae = model_statuses(context.settings)
    pending = install_pending(context.paths, _app_source(), anima_merger.__version__)
    output, output_problem = destination(args, context, request, hooks)
    free_gpu = hooks.free_gpu_mib(context.settings.gpu_index)
    available_ram = hooks.available_ram_mib()
    memory = memory_with_merge_advice(
        request, memory_plan(request, free_gpu, available_ram), free_gpu, available_ram
    )
    problems = _problems(loras, (text_encoder, vae), pending, output_problem, memory, merge)
    return Plan(context, model, request, loras, text_encoder, vae, output, memory, problems, merge)
