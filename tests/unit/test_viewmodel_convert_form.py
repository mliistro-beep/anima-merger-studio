"""The Convert form as a command: the arguments it makes, and that the real parsers take them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli
from anima_merger.cli_parsers import LORA_FORMATS as CLI_FORMATS
from anima_merger.cli_parsers import PRECISIONS as CLI_PRECISIONS
from anima_merger.cli_parsers import check_operation_args
from anima_merger.core.arch import GENERATIONS, PREFIXES
from anima_merger.jobs.spec import KNOWN_COMMANDS
from anima_merger.viewmodel.convert_form import (
    LORA_FORMATS,
    PRECISIONS,
    TARGET_BLOCKS,
    ConvertForm,
    ConvertOperation,
    InvalidConvertForm,
    convert_args,
    convert_job,
    convert_target,
    operation_label,
    parse_generation,
)


def base(tmp_path: Path, **changes: Any) -> ConvertForm:
    form = ConvertForm(file=str(tmp_path / "in.safetensors"), out=str(tmp_path / "out.safetensors"))
    return replace(form, **changes)


def parse_with_the_real_parser(args: tuple[str, ...]) -> Any:
    """The same path the command line takes: the parsers, then the usage checks."""
    parser, _, _, operations = cli.build_parsers()
    namespace = parser.parse_args(["--events", *args])
    check_operation_args(namespace, operations)
    return namespace


def test_the_values_are_the_ones_of_the_command_line() -> None:
    assert PRECISIONS == CLI_PRECISIONS and LORA_FORMATS == CLI_FORMATS
    assert TARGET_BLOCKS == tuple(GENERATIONS) == (28, 40, 52)


def test_the_commands_are_known_ones(tmp_path: Path) -> None:
    for operation in ConvertOperation:
        assert convert_args(base(tmp_path, operation=operation))[0] in KNOWN_COMMANDS


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16", "fp8"])
def test_every_precision_is_taken_by_the_real_parser(tmp_path: Path, precision: str) -> None:
    form = base(tmp_path, precision=precision)

    args = convert_args(form)

    assert args == (
        "convert",
        f"--out={tmp_path / 'out.safetensors'}",
        f"--precision={precision}",
        "--",
        str(tmp_path / "in.safetensors"),
    )
    parsed = parse_with_the_real_parser(args)
    assert (parsed.command, parsed.precision, parsed.format, parsed.prefix) == (
        "convert",
        precision,
        None,
        None,
    )
    assert parsed.file == tmp_path / "in.safetensors" and parsed.out == tmp_path / "out.safetensors"


@pytest.mark.parametrize("name", ["kohya", "peft"])
def test_every_format_is_taken_by_the_real_parser(tmp_path: Path, name: str) -> None:
    args = convert_args(base(tmp_path, operation=ConvertOperation.LORA_FORMAT, lora_format=name))

    assert args[:3] == ("convert", f"--out={tmp_path / 'out.safetensors'}", f"--format={name}")
    parsed = parse_with_the_real_parser(args)
    assert (parsed.format, parsed.precision, parsed.prefix) == (name, None, None)


@pytest.mark.parametrize("prefix", ["net.", "model.diffusion_model."])
def test_every_prefix_is_taken_by_the_real_parser(tmp_path: Path, prefix: str) -> None:
    args = convert_args(base(tmp_path, operation=ConvertOperation.PREFIX, prefix=prefix))

    assert args[2] == f"--prefix={prefix}" and prefix in PREFIXES
    parsed = parse_with_the_real_parser(args)
    assert (parsed.prefix, parsed.precision, parsed.format) == (prefix, None, None)


@pytest.mark.parametrize("blocks", ["28", "40", "52"])
def test_every_remap_target_is_taken_by_the_real_parser(tmp_path: Path, blocks: str) -> None:
    args = convert_args(
        base(tmp_path, operation=ConvertOperation.REMAP, target_blocks=blocks, source_blocks="")
    )

    assert args == (
        "remap",
        f"--out={tmp_path / 'out.safetensors'}",
        f"--blocks={blocks}",
        "--",
        str(tmp_path / "in.safetensors"),
    )
    parsed = parse_with_the_real_parser(args)
    assert (parsed.command, parsed.blocks, parsed.source_blocks) == ("remap", int(blocks), None)


@pytest.mark.parametrize("source", ["28", " 40 "])
def test_a_chosen_source_generation_is_written_and_parsed(tmp_path: Path, source: str) -> None:
    form = base(
        tmp_path, operation=ConvertOperation.REMAP, target_blocks="52", source_blocks=source
    )

    args = convert_args(form)

    assert args[3] == f"--source-blocks={source.strip()}"
    assert parse_with_the_real_parser(args).source_blocks == int(source)


def test_only_the_values_of_the_chosen_operation_reach_the_command(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        operation=ConvertOperation.PREFIX,
        precision="fp8",
        lora_format="kohya",
        target_blocks="52",
        source_blocks="28",
    )

    assert convert_args(form)[1:3] == (f"--out={tmp_path / 'out.safetensors'}", "--prefix=net.")


def test_switching_the_operation_keeps_the_other_values(tmp_path: Path) -> None:
    form = base(tmp_path, precision="fp16", target_blocks="52")

    switched = replace(replace(form, operation=ConvertOperation.REMAP), operation=form.operation)

    assert switched == form and switched.precision == "fp16" and switched.target_blocks == "52"


def test_a_relative_path_is_made_absolute_and_a_dash_name_is_no_option(tmp_path: Path) -> None:
    form = ConvertForm(file="-evil.safetensors", out="-out.safetensors")

    args = convert_args(form)

    assert args[1].startswith("--out=/") and args[1].endswith("/-out.safetensors")
    assert args[-2] == "--" and args[-1].endswith("/-evil.safetensors")
    assert convert_target(form) == Path(args[1].removeprefix("--out="))


def test_the_target_is_none_without_an_output() -> None:
    assert convert_target(ConvertForm(out="  ")) is None


def test_no_file_and_no_output_are_refused_with_the_field(tmp_path: Path) -> None:
    with pytest.raises(InvalidConvertForm, match="There is no file") as no_file:
        convert_args(base(tmp_path, file=" "))
    with pytest.raises(InvalidConvertForm, match="no output file") as no_out:
        convert_args(base(tmp_path, out=""))

    assert (no_file.value.field, no_out.value.field) == ("file", "out")


@pytest.mark.parametrize(
    ("changes", "field", "text"),
    [
        ({"precision": "fp4"}, "precision", "'fp4' is not a precision"),
        ({"precision": "keep"}, "precision", "'keep' is not a precision"),
        ({"operation": ConvertOperation.LORA_FORMAT, "lora_format": "x"}, "format", "LoRA format"),
        ({"operation": ConvertOperation.PREFIX, "prefix": ""}, "prefix", "'' is not a key prefix"),
        ({"operation": ConvertOperation.REMAP, "target_blocks": "41"}, "blocks", "28, 40 or 52"),
        (
            {"operation": ConvertOperation.REMAP, "source_blocks": "x"},
            "source-blocks",
            "or Automatic",
        ),
    ],
)
def test_a_value_the_command_does_not_take_is_refused_with_its_field(
    tmp_path: Path, changes: dict[str, Any], field: str, text: str
) -> None:
    with pytest.raises(InvalidConvertForm, match=text) as raised:
        convert_args(base(tmp_path, **changes))

    assert raised.value.field == field


def test_parse_generation_reads_a_generation_or_automatic() -> None:
    assert parse_generation("40", "f", "x", automatic_ok=False) == 40
    assert parse_generation("  ", "f", "x", automatic_ok=True) is None
    for text in ("", "0x28", "２８", "-28", "29"):
        with pytest.raises(InvalidConvertForm):
            parse_generation(text, "f", "The target", automatic_ok=False)


def test_the_job_has_a_label_for_the_queue(tmp_path: Path) -> None:
    labels = {
        operation: convert_job(base(tmp_path, operation=operation)).label
        for operation in ConvertOperation
    }

    assert labels == {
        ConvertOperation.PRECISION: "Convert in.safetensors to bf16",
        ConvertOperation.LORA_FORMAT: "Convert in.safetensors to the peft format",
        ConvertOperation.PREFIX: "Change the key prefix of in.safetensors to net.",
        ConvertOperation.REMAP: "Remap in.safetensors to 40 blocks",
    }
    assert convert_job(base(tmp_path)).args == convert_args(base(tmp_path))


def test_every_operation_has_its_own_words() -> None:
    assert [operation_label(operation) for operation in ConvertOperation] == [
        "Change the precision",
        "Change the LoRA format",
        "Change the key prefix",
        "Remap a LoRA to a larger generation",
    ]
