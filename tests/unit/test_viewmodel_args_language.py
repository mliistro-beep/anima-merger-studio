"""The arguments the forms build for the command are the same in every language: only what the
user reads is translated, never what the command receives."""

from collections.abc import Callable

import pytest

from anima_merger.i18n import set_language
from anima_merger.viewmodel.bake_form import BakeForm, BakeLoraRow, bake_args
from anima_merger.viewmodel.convert_form import ConvertForm, ConvertOperation, convert_args
from anima_merger.viewmodel.lora_extract_form import LoraExtractForm, lora_extract_args
from anima_merger.viewmodel.lora_merge_form import LoraMergeForm, lora_merge_args
from anima_merger.viewmodel.lora_resize_form import LoraResizeForm, lora_resize_args
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource, merge_args

MERGE_FORMS = (
    MergeForm(
        model_a="/m/a.safetensors",
        model_b="/m/b.safetensors",
        preset="ramp_up",
        low="0.1",
        high="0.9",
        out="/m/out.safetensors",
    ),
    MergeForm(
        model_a="/m/a.safetensors",
        model_b="/m/b.safetensors",
        model_c="/m/c.safetensors",
        method="add_difference",
        source=WeightsSource.MANUAL,
        weights_text="global=0.5, blocks.0-13=0.2",
        precision="bf16",
        keep_prefix=True,
        new_blocks="from_source",
        no_hash=True,
        out="/m/out.safetensors",
    ),
    MergeForm(
        model_a="/m/a.safetensors",
        model_b="/m/b.safetensors",
        source=WeightsSource.RANDOM,
        seed="42",
        out="/m/out.safetensors",
    ),
    MergeForm(
        model_a="/m/a.safetensors",
        model_b="/m/b.safetensors",
        method="cosine_a",
        out="/m/out.safetensors",
    ),
)
BAKE_FORMS = (
    BakeForm(
        checkpoint="/m/base.safetensors",
        loras=(
            BakeLoraRow("/m/l1.safetensors", strength="0.8"),
            BakeLoraRow("/m/l2.safetensors", weights="global=0.5", source_blocks="40"),
        ),
        precision="fp16",
        keep_prefix=True,
        no_hash=True,
        te_dir="/m/te",
        out="/m/baked.safetensors",
    ),
)
LORA_MERGE_FORMS = (
    LoraMergeForm(
        loras=(
            BakeLoraRow("/m/l1.safetensors", strength="0.4"),
            BakeLoraRow("/m/l2.safetensors", strength="-0.5", weights="global=0.5"),
        ),
        out="/m/merged.safetensors",
    ),
    LoraMergeForm(
        loras=(
            BakeLoraRow("/m/l1.safetensors"),
            BakeLoraRow("/m/l2.safetensors", source_blocks="40"),
        ),
        mode="svd",
        rank="32",
        rank_method="sv_fro",
        rank_param="0.95",
        no_te=True,
        metadata="first",
        file_format="peft",
        precision="bf16",
        no_hash=True,
        out="/m/merged.safetensors",
    ),
)
RESIZE_FORMS = (
    LoraResizeForm(lora="/m/l.safetensors", rank="16", out="/m/small.safetensors"),
    LoraResizeForm(
        lora="/m/l.safetensors",
        rank_method="sv_fro",
        rank_param="0.95",
        source_blocks="40",
        no_te=True,
        metadata="minimal",
        file_format="peft",
        precision="bf16",
        no_hash=True,
        csv="/m/table.csv",
        out="/m/small.safetensors",
    ),
    LoraResizeForm(
        lora="/m/l.safetensors",
        rank="32",
        rank_method="sv_knee",
        rank_param="1",
        out="/m/small.safetensors",
    ),
)
EXTRACT_FORMS = (
    LoraExtractForm(base="/m/a.safetensors", tuned="/m/b.safetensors", out="/m/d.safetensors"),
    LoraExtractForm(
        base="/m/a.safetensors",
        tuned="/m/b.safetensors",
        rank="128",
        rank_method="sv_fro",
        rank_param="0.95",
        adaln=True,
        llm_adapter=True,
        file_format="peft",
        precision="bf16",
        no_hash=True,
        csv="/m/table.csv",
        out="/m/d.safetensors",
    ),
)
CONVERT_FORMS = tuple(
    ConvertForm(
        file="/m/file.safetensors",
        operation=operation,
        precision="fp16",
        lora_format="kohya",
        prefix="model.diffusion_model.",
        target_blocks="52",
        source_blocks="28",
        out="/m/new.safetensors",
    )
    for operation in ConvertOperation
)


def in_both_languages[T](build: Callable[[], T]) -> tuple[T, T]:
    set_language("it")
    italian = build()
    set_language("en")
    return build(), italian


@pytest.mark.parametrize("form", MERGE_FORMS)
@pytest.mark.parametrize("check", [False, True])
def test_the_merge_arguments_are_the_same_in_italian_and_english(
    form: MergeForm, check: bool
) -> None:
    english, italian = in_both_languages(lambda: merge_args(form, check=check))

    assert english == italian


@pytest.mark.parametrize("form", BAKE_FORMS)
@pytest.mark.parametrize("check", [False, True])
def test_the_bake_arguments_are_the_same_in_italian_and_english(
    form: BakeForm, check: bool
) -> None:
    english, italian = in_both_languages(lambda: bake_args(form, check=check))

    assert english == italian


@pytest.mark.parametrize("form", CONVERT_FORMS)
def test_the_convert_arguments_are_the_same_in_italian_and_english(form: ConvertForm) -> None:
    english, italian = in_both_languages(lambda: convert_args(form))

    assert english == italian


@pytest.mark.parametrize("form", LORA_MERGE_FORMS)
@pytest.mark.parametrize("check", [False, True])
def test_the_lora_merge_arguments_are_the_same_in_italian_and_english(
    form: LoraMergeForm, check: bool
) -> None:
    english, italian = in_both_languages(lambda: lora_merge_args(form, check=check))

    assert english == italian


@pytest.mark.parametrize("form", RESIZE_FORMS)
@pytest.mark.parametrize("check", [False, True])
def test_the_lora_resize_arguments_are_the_same_in_italian_and_english(
    form: LoraResizeForm, check: bool
) -> None:
    english, italian = in_both_languages(lambda: lora_resize_args(form, check=check))

    assert english == italian


@pytest.mark.parametrize("form", EXTRACT_FORMS)
@pytest.mark.parametrize("check", [False, True])
def test_the_lora_extract_arguments_are_the_same_in_italian_and_english(
    form: LoraExtractForm, check: bool
) -> None:
    english, italian = in_both_languages(lambda: lora_extract_args(form, check=check))

    assert english == italian
