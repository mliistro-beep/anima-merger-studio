"""What the Preview page checks before Check and Start, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do. It reads the file system only to look: the files exist
and the image file is a new `.png` in an existing folder (the same check `generate` makes). The
block counts come from the headers read by the model fields: the checkpoint's, and for each LoRA
the smallest generation that holds its blocks. A LoRA for more blocks than the checkpoint is
refused here; one for fewer blocks is left to Check, which gives the ready `remap` line.

The notes are not problems: the estimate of the text encoder limit, and the text encoder part of a
LoRA, which `generate` does not apply (as ComfyUI's "model only" loader).
"""

from collections.abc import Callable, Sequence

from anima_merger.cli_generate_output import check_image_destination
from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.preview.request import MAX_TEXT_TOKENS
from anima_merger.viewmodel.form_checks import FormProblem, capital, file_problems
from anima_merger.viewmodel.lora_row_checks import file_of_row_problems, strength_problems
from anima_merger.viewmodel.model_summary import FileFacts, ModelPathError, check_model_path
from anima_merger.viewmodel.preview_connector import connector_problem
from anima_merger.viewmodel.preview_form import (
    MAX_PAGE_LORAS,
    InvalidPreviewForm,
    PreviewForm,
    final_negative,
    final_prompt,
    output_options,
    parse_cfg,
    parse_flow_shift,
    parse_seed,
    parse_side,
    parse_steps,
    preview_target,
    sampler_options,
    text_options,
)
from anima_merger.viewmodel.preview_prompt import estimated_tokens, near_token_limit


def _checkpoint_problems(form: PreviewForm, count: int | None) -> list[FormProblem]:
    text = form.checkpoint.strip()
    if not text:
        return [FormProblem("checkpoint", t("Choose the checkpoint that makes the image."))]
    unusable = file_problems(
        "checkpoint",
        text,
        count,
        unusable=lambda problem: t("Checkpoint: {problem}", problem=problem),
        not_ready=t(
            "The checkpoint cannot be used yet. If its file is still being read, wait a "
            "moment; otherwise read the message under the field and choose another file."
        ),
    )
    if unusable:
        return unusable
    refused = connector_problem(text)
    if refused is None:
        return []
    return [FormProblem("checkpoint", t("Checkpoint: {problem}", problem=refused))]


def _caught(read: Callable[[], object]) -> list[FormProblem]:
    try:
        read()
    except InvalidPreviewForm as problem:
        return [FormProblem(problem.field, str(problem))]
    return []


def _text_problems(form: PreviewForm) -> list[FormProblem]:
    if not final_prompt(form):
        return [FormProblem("prompt", t("Write the prompt: what the image should show."))]
    return _caught(lambda: text_options(form))


def _too_large_text(number: int, found: int, checkpoint: int, *, merging: bool) -> str:
    if merging:
        return t(
            "LoRA {number} holds at least {found} blocks but the temporary merge has {checkpoint} "
            "(those of its model A): a LoRA for more blocks than the model is refused. Merge "
            "models with enough blocks on the Merge page, or choose another LoRA.",
            number=number,
            found=found,
            checkpoint=checkpoint,
        )
    return t(
        "LoRA {number} holds at least {found} blocks but the checkpoint has {checkpoint}: a "
        "LoRA for more blocks than the checkpoint is refused. Choose a checkpoint with enough "
        "blocks, or another LoRA.",
        number=number,
        found=found,
        checkpoint=checkpoint,
    )


def _lora_problems(
    form: PreviewForm, checkpoint: int | None, counts: Sequence[int | None]
) -> list[FormProblem]:
    if len(form.loras) > MAX_PAGE_LORAS:
        return [
            FormProblem(
                "loras",
                t(
                    "{count} LoRAs are in the list, but this page takes at most {maximum}. "
                    "Remove some.",
                    count=len(form.loras),
                    maximum=MAX_PAGE_LORAS,
                ),
            )
        ]
    problems: list[FormProblem] = []
    for index, row in enumerate(form.loras):
        count = counts[index] if index < len(counts) else None
        unusable = file_of_row_problems(row, index, count)
        problems += unusable or strength_problems(row, index)
        if not unusable and count is not None and checkpoint is not None and count > checkpoint:
            text = _too_large_text(index + 1, count, checkpoint, merging=form.merge is not None)
            problems.append(FormProblem(f"lora-{index}", text))
    return problems


def _value_problems(form: PreviewForm) -> list[FormProblem]:
    checks: list[Callable[[], object]] = []
    if form.size_format == "custom":
        checks += [
            lambda: parse_side(form.width, "width"),
            lambda: parse_side(form.height, "height"),
        ]
    checks += [
        lambda: parse_steps(form.steps, "steps"),
        lambda: parse_cfg(form.cfg, "cfg"),
        lambda: parse_seed(form.seed, "seed"),
        lambda: sampler_options(form),
        lambda: parse_flow_shift(form.flow_shift, "flow-shift"),
    ]
    return [problem for check in checks for problem in _caught(check)]


def _output_problems(form: PreviewForm) -> list[FormProblem]:
    target = preview_target(form)
    if target is None:
        return []
    problems = _caught(lambda: output_options(form))
    if problems:
        return problems
    try:
        check_image_destination(target)
    except AnimaMergerError as problem:
        text = t("The image file cannot be used. {problem}", problem=capital(str(problem)))
        return [FormProblem("out", text)]
    return []


def _merge_problems(form: PreviewForm) -> list[FormProblem]:
    """Each model of a temporary merge: a `.safetensors` file that exists; its model A without
    the Semantic Connector, which the merge would keep."""
    if form.merge is None:
        return []
    problems = []
    for index, path in enumerate(form.merge.models):
        try:
            check_model_path(path)
            problem = connector_problem(path) if index == 0 else None
        except ModelPathError as exc:
            problem = str(exc)
        if problem is not None:
            text = t(
                "The model {path} of the temporary merge cannot be used. {problem}",
                path=path,
                problem=problem,
            )
            problems.append(FormProblem("merge", text))
    return problems


def validate_form(
    form: PreviewForm,
    checkpoint_count: int | None,
    lora_counts: Sequence[int | None],
    *,
    with_checkpoint: bool = True,
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run.
    `checkpoint_count` is the block count of the checkpoint and `lora_counts` the smallest
    generation of each LoRA row (None: not known). Without the checkpoint (the Explore mode
    merges its own models) it is neither asked for nor compared with the LoRAs. A temporary
    merge takes the place of the checkpoint: the LoRAs are compared with its model A."""
    if form.merge is not None:
        with_checkpoint = False
        checkpoint_count = form.merge.block_count
    elif not with_checkpoint:
        checkpoint_count = None
    return (
        *(_checkpoint_problems(form, checkpoint_count) if with_checkpoint else ()),
        *_text_problems(form),
        *_lora_problems(form, checkpoint_count, lora_counts),
        *_value_problems(form),
        *_merge_problems(form),
        *_output_problems(form),
    )


def prompt_notes(form: PreviewForm) -> tuple[str, ...]:
    """A note when the prompt or the negative is near the limit of the text encoder."""
    notes = []
    for text, name in ((final_prompt(form), t("prompt")), (final_negative(form), t("negative"))):
        if near_token_limit(text):
            notes.append(
                t(
                    "The {name} is about {tokens} tokens long (an estimate) and the text encoder "
                    "reads at most {limit}: what is past the limit is cut and has no effect. "
                    "Shorten it, or its template.",
                    name=name,
                    tokens=estimated_tokens(text),
                    limit=MAX_TEXT_TOKENS,
                )
            )
    return tuple(notes)


def text_encoder_note(facts: FileFacts | None) -> str:
    """The note of a LoRA row whose file has a text encoder part, else ""."""
    if facts is None or not facts.has_text_encoder:
        return ""
    return t(
        "This LoRA also has a text encoder part, which the preview does not apply (as the "
        "'model only' loader of ComfyUI): the image may differ a little from one made in Krita "
        "or ComfyUI with the full LoRA."
    )
