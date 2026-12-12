"""The Blocks mode of the Preview page: its options and the arguments of the `blocks` job."""

from pathlib import Path

import pytest

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.preview_blocks_form import (
    BlocksForm,
    blocks_args,
    blocks_cell_count,
    blocks_job,
    blocks_options,
)
from anima_merger.viewmodel.preview_form import InvalidPreviewForm, PreviewForm

A = BakeLoraRow("/l/a.safetensors", strength="0.8")
B = BakeLoraRow("/l/b.safetensors")
BASE = PreviewForm(checkpoint="/m/base.safetensors", prompt="1girl", loras=(A, B))


def test_the_defaults_are_four_groups_at_value_zero() -> None:
    assert blocks_options(BASE, BlocksForm()) == [("--value", "0.0"), ("--groups", "4")]
    assert blocks_cell_count(BlocksForm()) == 6  # with the reference and the LoRA off


def test_a_list_of_blocks_replaces_the_groups() -> None:
    form = BlocksForm(groups="3", value="0.5", blocks=" 0-10,18-27 ")

    assert blocks_options(BASE, form) == [("--value", "0.5"), ("--blocks", "0-10,18-27")]
    assert blocks_cell_count(form) == 4


def test_the_lora_analysed_goes_first_and_the_others_keep_their_order(tmp_path: Path) -> None:
    args = blocks_args(BASE, BlocksForm(lora="2"), tmp_path / "b")

    loras = [arg for arg in args if arg.startswith(("--lora=", "--strength="))]
    assert loras == ["--lora=/l/b.safetensors", "--lora=/l/a.safetensors", "--strength=0.8"]
    assert args[0] == "blocks" and args[-1] == f"--out={tmp_path / 'b'}"


def test_a_check_has_no_folder_and_the_label_names_the_checkpoint() -> None:
    args = blocks_args(BASE, BlocksForm(), None, check=True)

    assert args[-1] == "--check" and not any(a.startswith("--out") for a in args)
    assert "base.safetensors" in blocks_job(BASE, BlocksForm(), None, check=True).label


@pytest.mark.parametrize(
    ("base", "form", "field", "words"),
    [
        (
            PreviewForm(checkpoint="/m/c.safetensors", prompt="x"),
            BlocksForm(),
            "blocks-lora",
            "LoRA",
        ),
        (BASE, BlocksForm(lora="3"), "blocks-lora", "LoRA 3"),
        (
            PreviewForm(
                checkpoint="/m/c.safetensors", prompt="x", loras=(BakeLoraRow("/l/a", "0"),)
            ),
            BlocksForm(),
            "blocks-lora",
            "strength",
        ),
        (BASE, BlocksForm(value="1"), "blocks-value", "1"),
        (BASE, BlocksForm(value="11"), "blocks-value", "-10"),
        (BASE, BlocksForm(value="x"), "blocks-value", "-10"),
        (BASE, BlocksForm(groups="0"), "blocks-groups", "98"),
        (BASE, BlocksForm(groups="99"), "blocks-groups", "98"),
        (BASE, BlocksForm(blocks="a-b"), "blocks-list", "0-10,18-27"),
    ],
)
def test_a_wrong_option_says_what_to_do(
    base: PreviewForm, form: BlocksForm, field: str, words: str
) -> None:
    with pytest.raises(InvalidPreviewForm, match=words) as raised:
        blocks_options(base, form)

    assert raised.value.field == field


def test_the_cell_count_of_options_that_cannot_be_read_is_none() -> None:
    assert blocks_cell_count(BlocksForm(groups="x")) is None
    assert blocks_cell_count(BlocksForm(blocks="a-b")) is None


def test_a_strength_that_is_not_a_number_is_said_on_the_lora_analysed() -> None:
    base = PreviewForm(
        checkpoint="/m/c.safetensors", prompt="x", loras=(BakeLoraRow("/l/a", "strong"),)
    )

    with pytest.raises(InvalidPreviewForm, match="strength") as raised:
        blocks_options(base, BlocksForm())

    assert raised.value.field == "blocks-lora"


def test_some_groups_and_the_job_of_a_run(tmp_path: Path) -> None:
    form = BlocksForm(groups="6")

    assert blocks_options(BASE, form)[-1] == ("--groups", "6")
    assert "Block analysis" in blocks_job(BASE, form, tmp_path / "b").label


def test_a_lora_analysed_that_left_the_list_is_said() -> None:
    with pytest.raises(InvalidPreviewForm, match="no longer in the list") as raised:
        blocks_options(BASE, BlocksForm(lora=""))

    assert raised.value.field == "blocks-lora"
