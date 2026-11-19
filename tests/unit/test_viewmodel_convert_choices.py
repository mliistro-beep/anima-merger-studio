"""What the Convert page offers for each kind of file, and the reason for what it does not."""

from pathlib import Path

import pytest

from anima_merger.core.inspect import inspect_file
from anima_merger.core.io import read_header
from anima_merger.core.remap_lora import remap_lora
from anima_merger.viewmodel.convert_choices import (
    Choice,
    allowed_values,
    blocks_choices,
    find,
    format_choices,
    operation_choices,
    precision_choices,
    prefix_choices,
    source_choices,
)
from anima_merger.viewmodel.convert_form import ConvertOperation
from anima_merger.viewmodel.model_summary import FLOAT_DTYPES, FileFacts, file_facts
from tests.st_files import write_raw
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE, write_checkpoint, write_lora

CHECKPOINT = FileFacts(False, 28, prefix="net.", float_dtypes=("BF16",))
LORA = FileFacts(True, 28, lora_format="kohya")


def reasons(choices: tuple[Choice, ...]) -> dict[str, str]:
    return {choice.value: choice.reason for choice in choices if not choice.allowed}


def test_the_float_types_are_the_ones_the_core_reads_as_weights() -> None:
    from anima_merger.core.io_tensor_data import WEIGHT_DTYPES

    assert WEIGHT_DTYPES == FLOAT_DTYPES


def test_the_facts_of_real_files_are_read_from_their_headers(tmp_path: Path) -> None:
    base = write_checkpoint(tmp_path / "a.safetensors", blocks=28, prefix=PREFIX_BASE)
    aesthetic = write_checkpoint(tmp_path / "b.safetensors", blocks=40, prefix=PREFIX_AESTHETIC)
    kohya = write_lora(tmp_path / "k.safetensors", blocks=28, fmt="kohya", text_encoder=True)
    peft = write_lora(tmp_path / "p.safetensors", blocks=40, fmt="peft")

    facts = [file_facts(inspect_file(str(path))) for path in (base, aesthetic, kohya, peft)]

    assert facts[0] == FileFacts(False, 28, "net.", ("BF16",))
    assert facts[1] == FileFacts(False, 40, "model.diffusion_model.", ("BF16",))
    kohya_dit, peft_dit = (
        inspect_file(str(path)).lora.dit_modules  # type: ignore[union-attr]
        for path in (kohya, peft)
    )
    assert kohya_dit > 0 and peft_dit > 0  # the facts carry the transformer modules of the report
    assert facts[2] == FileFacts(
        True, 28, lora_format="kohya", has_text_encoder=True, dit_modules=kohya_dit
    )
    assert facts[3] == FileFacts(
        True, 40, lora_format="peft", has_text_encoder=False, dit_modules=peft_dit
    )


def test_the_stamp_of_a_real_remap_is_in_the_facts(tmp_path: Path) -> None:
    source = write_lora(tmp_path / "k.safetensors", blocks=28, fmt="kohya")
    dest = tmp_path / "r.safetensors"
    remap_lora(read_header(source), dest, 52, protected=[])

    plain, stamped = (file_facts(inspect_file(str(path))) for path in (source, dest))

    assert plain is not None and plain.remap_stamp_to is None
    assert stamped is not None and stamped.remap_stamp_to == 52


def test_a_file_that_is_no_model_has_no_facts(tmp_path: Path) -> None:
    path = write_raw(tmp_path / "x.safetensors", b"not a header")

    assert file_facts(inspect_file(str(path))) is None


def test_without_facts_everything_is_allowed() -> None:
    for choices in (
        operation_choices(None),
        precision_choices(None),
        format_choices(None),
        prefix_choices(None),
        source_choices(None),
        blocks_choices(None, ""),
    ):
        assert all(choice.allowed for choice in choices)
    assert [c.value for c in operation_choices(None)] == ["precision", "format", "prefix", "remap"]
    assert [c.value for c in blocks_choices(None, "")] == ["28", "40", "52"]
    assert [c.value for c in source_choices(None)] == ["", "28", "40", "52"]


def test_a_checkpoint_may_change_precision_and_prefix_only() -> None:
    choices = operation_choices(CHECKPOINT)

    assert allowed_values(choices) == ("precision", "prefix")
    assert reasons(choices)["format"].startswith("Changing the format is only for LoRA files")
    assert "not remapped on its own" in reasons(choices)["remap"]
    assert "Merge page" in reasons(choices)["remap"]


def test_a_lora_may_change_precision_format_and_remap_but_not_the_prefix() -> None:
    choices = operation_choices(LORA)

    assert allowed_values(choices) == ("precision", "format", "remap")
    assert reasons(choices) == {
        "prefix": "The key prefix is about checkpoints, and this file is a LoRA. Choose another "
        "operation."
    }


def test_a_lora_that_cannot_go_anywhere_is_told_why() -> None:
    kohya_with_te = FileFacts(True, 28, lora_format="kohya", has_text_encoder=True)

    format_text = reasons(operation_choices(kohya_with_te))["format"]

    assert format_text.startswith("No format is left to convert to.")
    assert "already in the kohya format" in format_text and "text encoder part" in format_text
    full = reasons(operation_choices(FileFacts(True, 52, lora_format="peft")))["remap"]
    assert full == (
        "This LoRA already reaches the largest generation (52 blocks), so there is no larger "
        "one to move it to."
    )
    no_blocks = reasons(operation_choices(FileFacts(True, None, lora_format="peft")))["remap"]
    assert "could not be worked out" in no_blocks


def test_fp8_is_for_checkpoints_and_the_type_the_file_has_is_excluded() -> None:
    assert reasons(precision_choices(LORA)) == {
        "fp8": "fp8 is only for checkpoints: the values of a LoRA are small, and fp8 would "
        "turn many of them into zero. Choose bf16, fp16 or fp32."
    }
    assert reasons(precision_choices(CHECKPOINT)) == {
        "bf16": "This checkpoint is already stored in bf16, so there is nothing to change. "
        "Choose another precision."
    }
    mixed = FileFacts(False, 28, float_dtypes=("BF16", "F32"))
    assert allowed_values(precision_choices(mixed)) == ("fp32", "bf16", "fp16", "fp8")
    with_f64 = FileFacts(False, 28, float_dtypes=("F32", "F64"))
    assert allowed_values(precision_choices(with_f64)) == ("fp32", "bf16", "fp16", "fp8")
    fp8 = FileFacts(False, 28, float_dtypes=("F8_E4M3",))
    assert allowed_values(precision_choices(fp8)) == ("fp32", "bf16", "fp16")


def test_the_format_the_file_has_and_peft_with_a_text_encoder_are_excluded() -> None:
    assert reasons(format_choices(LORA)) == {
        "kohya": "This LoRA is already in the kohya format. Choose the other format."
    }
    assert reasons(format_choices(FileFacts(True, 28, lora_format="peft"))) == {
        "peft": "This LoRA is already in the peft format. Choose the other format."
    }
    assert reasons(format_choices(FileFacts(True, 28, lora_format="kohya", has_text_encoder=True)))[
        "peft"
    ].startswith("This LoRA has a text encoder part, and a PEFT file cannot hold it")
    assert allowed_values(format_choices(CHECKPOINT)) == ("kohya", "peft")


def test_the_prefix_the_checkpoint_has_is_excluded() -> None:
    assert reasons(prefix_choices(CHECKPOINT)) == {
        "net.": "This checkpoint already uses the prefix net. Choose the other prefix."
    }
    unknown = FileFacts(False, 28, prefix=None)
    assert allowed_values(prefix_choices(unknown)) == ("net.", "model.diffusion_model.")


def test_a_made_for_generation_must_hold_the_blocks_of_the_lora() -> None:
    forty = FileFacts(True, 40, lora_format="kohya")

    choices = source_choices(forty)

    assert allowed_values(choices) == ("", "40", "52")
    assert reasons(choices) == {
        "28": "This LoRA has modules in blocks that only a generation of 40 blocks or more has, "
        "so it cannot be made for 28. Choose 40 or more, or Automatic."
    }


def test_a_remap_goes_only_to_a_larger_generation_than_the_source() -> None:
    assert allowed_values(blocks_choices(LORA, "")) == ("40", "52")
    assert allowed_values(blocks_choices(LORA, "40")) == ("52",)
    assert allowed_values(blocks_choices(LORA, "52")) == ()
    assert reasons(blocks_choices(LORA, ""))["28"] == (
        "28 blocks is not larger than the generation the LoRA is made for (28 blocks): a remap "
        "only goes to a larger one. Choose a larger target."
    )
    assert allowed_values(blocks_choices(FileFacts(True, 40), "")) == ("52",)
    assert allowed_values(blocks_choices(LORA, "x")) == ("28", "40", "52")  # the check says it
    assert allowed_values(blocks_choices(FileFacts(True, None), "")) == ("28", "40", "52")


def test_the_stamp_of_an_earlier_remap_is_the_source_unless_it_is_below_the_blocks() -> None:
    stamped = FileFacts(True, 28, lora_format="kohya", remap_stamp_to=40)

    refused = reasons(blocks_choices(stamped, ""))

    assert allowed_values(blocks_choices(stamped, "")) == ("52",)
    assert refused["40"] == (
        "40 blocks is not larger than 40 blocks, the generation this LoRA was already remapped "
        "to: a remap only goes to a larger one. Choose a larger target, or, if that stamp is "
        'wrong, set "Made for" in Advanced mode.'
    )
    assert allowed_values(blocks_choices(stamped, "28")) == ("40", "52")  # what is given wins
    below = FileFacts(True, 40, lora_format="kohya", remap_stamp_to=28)  # below the floor
    assert allowed_values(blocks_choices(below, "")) == ("52",)
    assert (
        "the generation the LoRA is made for (40 blocks)"
        in reasons(blocks_choices(below, ""))["40"]
    )


def test_find_returns_the_choice_or_none() -> None:
    choices = precision_choices(None)

    assert find(choices, "fp16") == Choice("fp16") and find(choices, "fp4") is None


@pytest.mark.parametrize("operation", list(ConvertOperation))
def test_every_operation_is_listed_once(operation: ConvertOperation) -> None:
    assert [c.value for c in operation_choices(LORA)].count(operation.value) == 1
