"""The Resize LoRA form as a command: the arguments it makes, and the real parser takes them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli
from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_lora_resize_parser import RESIZE_METADATA_MODES
from anima_merger.cli_parsers import KEEP_PRECISION as CLI_KEEP
from anima_merger.cli_parsers import LORA_FORMATS as CLI_FORMATS
from anima_merger.cli_parsers import check_operation_args
from anima_merger.cli_rank_options import RANK_METHODS as CLI_METHODS
from anima_merger.core.arch import GENERATIONS
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.jobs.spec import KNOWN_COMMANDS
from anima_merger.viewmodel.lora_resize_form import (
    AUTOMATIC,
    DEFAULT_FORMAT,
    DEFAULT_METADATA,
    FIXED_METHOD,
    KEEP_PRECISION,
    LORA_FORMATS,
    MAX_PARAM_CHARS,
    METADATA_MODES,
    PRECISIONS,
    RANK_METHODS,
    InvalidLoraResizeForm,
    LoraResizeForm,
    lora_resize_args,
    lora_resize_csv,
    lora_resize_job,
    lora_resize_target,
    parse_made_for,
)


def base(tmp_path: Path, **changes: Any) -> LoraResizeForm:
    form = LoraResizeForm(
        lora=str(tmp_path / "in.safetensors"),
        rank="16",
        out=str(tmp_path / "out.safetensors"),
    )
    return replace(form, **changes)


def parse_with_the_real_parser(args: tuple[str, ...]) -> Any:
    parser, _, _, operations = cli.build_parsers()
    namespace = parser.parse_args(["--events", *args])
    check_operation_args(namespace, operations)
    return namespace


def refused(form: LoraResizeForm, field: str) -> str:
    with pytest.raises(InvalidLoraResizeForm) as caught:
        lora_resize_args(form)
    assert caught.value.field == field
    return str(caught.value)


def test_the_values_are_the_ones_of_the_command_line() -> None:
    assert KEEP_PRECISION == CLI_KEEP and LORA_FORMATS == CLI_FORMATS
    assert PRECISIONS == LORA_PRECISIONS and RANK_METHODS == CLI_METHODS
    assert METADATA_MODES == RESIZE_METADATA_MODES
    assert {mode.value for mode in MetadataMode} >= set(METADATA_MODES)
    assert (DEFAULT_METADATA, DEFAULT_FORMAT, FIXED_METHOD) == ("first", "kohya", "fixed")


def test_the_command_is_a_known_one(tmp_path: Path) -> None:
    assert lora_resize_args(base(tmp_path))[0] in KNOWN_COMMANDS


def test_the_simple_form_is_the_output_the_rank_and_the_lora(tmp_path: Path) -> None:
    form = base(tmp_path)

    args = lora_resize_args(form)

    assert args == (
        "lora-resize",
        f"--out={tmp_path / 'out.safetensors'}",
        "--rank=16",
        "--",
        str(tmp_path / "in.safetensors"),
    )
    assert lora_resize_args(form, check=True)[-3:] == ("--check", "--", args[-1])


def test_the_default_values_write_nothing(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        metadata="first",
        file_format="kohya",
        precision="keep",
        source_blocks=AUTOMATIC,
        rank_param="0.9",  # kept for a dynamic method: not sent with fixed
    )

    assert lora_resize_args(form) == lora_resize_args(base(tmp_path))


def test_every_option_is_written_in_the_order_of_the_page(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        rank="32",
        rank_method="sv_cumulative",
        rank_param="0.95",
        source_blocks="40",
        no_te=True,
        metadata="minimal",
        file_format="peft",
        precision="bf16",
        no_hash=True,
        csv=str(tmp_path / "table.csv"),
    )

    assert lora_resize_args(form, check=True) == (
        "lora-resize",
        f"--out={tmp_path / 'out.safetensors'}",
        "--rank=32",
        "--rank-method=sv_cumulative",
        "--rank-param=0.95",
        "--source-blocks=40",
        "--no-te",
        "--metadata=minimal",
        "--format=peft",
        "--precision=bf16",
        "--no-hash",
        "--check",
        "--",
        str(tmp_path / "in.safetensors"),
    )
    assert f"--csv={tmp_path / 'table.csv'}" in lora_resize_args(form)


def test_the_table_goes_to_the_start_only_so_that_a_check_writes_nothing(tmp_path: Path) -> None:
    form = base(tmp_path, csv=str(tmp_path / "table.csv"))

    assert f"--csv={tmp_path / 'table.csv'}" in lora_resize_args(form)
    assert not any(a.startswith("--csv") for a in lora_resize_args(form, check=True))
    assert lora_resize_args(form, check=True) == lora_resize_args(replace(form, csv=""), check=True)


def test_a_dynamic_method_takes_the_rank_only_when_it_is_typed(tmp_path: Path) -> None:
    dynamic = base(tmp_path, rank="", rank_method="sv_fro", rank_param="0.9")

    without = lora_resize_args(dynamic)
    with_rank = lora_resize_args(replace(dynamic, rank=" 24 "))

    assert not any(arg.startswith("--rank=") for arg in without)
    assert without[2:4] == ("--rank-method=sv_fro", "--rank-param=0.9")
    assert with_rank[2] == "--rank=24"


def test_the_fixed_method_sends_the_rank_alone(tmp_path: Path) -> None:
    form = base(tmp_path, rank="16", rank_method="fixed", rank_param="0.5")

    assert lora_resize_args(form)[2:4] == ("--rank=16", "--")


@pytest.mark.parametrize(
    "form_changes",
    [
        {},
        {"rank": "1"},
        {"rank": str(MAX_LORA_RANK)},
        {"rank": "", "rank_method": "sv_fro", "rank_param": "0.95"},
        {"rank": "64", "rank_method": "sv_ratio", "rank_param": "2"},
        {"rank": "64", "rank_method": "sv_cumulative", "rank_param": "1"},
        {"rank": "64", "rank_method": "sv_knee", "rank_param": "1e-3"},
        {"source_blocks": "28", "no_te": True, "metadata": "merged", "file_format": "peft"},
        {"metadata": "all", "precision": "fp32", "no_hash": True, "source_blocks": "52"},
        {"metadata": "minimal", "precision": "fp16", "csv": "/x/table.csv"},
    ],
)
@pytest.mark.parametrize("check", [False, True])
def test_the_real_parser_takes_what_the_form_writes(
    tmp_path: Path, form_changes: dict[str, Any], check: bool
) -> None:
    form = base(tmp_path, **form_changes)

    namespace = parse_with_the_real_parser(lora_resize_args(form, check=check))

    assert namespace.command == "lora-resize" and namespace.check is check
    assert namespace.lora == Path(form.lora) and namespace.out == Path(form.out)
    assert namespace.rank == (int(form.rank) if form.rank.strip() else None)
    method = None if form.rank_method == FIXED_METHOD else form.rank_method
    assert namespace.rank_method == method
    assert namespace.rank_param == (float(form.rank_param) if method else None)
    assert namespace.source_blocks == (int(form.source_blocks) if form.source_blocks else None)
    assert namespace.no_te == form.no_te and namespace.no_hash == form.no_hash
    assert namespace.metadata == form.metadata and namespace.format == form.file_format
    assert namespace.precision == form.precision
    assert namespace.csv == (Path(form.csv) if form.csv and not check else None)


def test_the_real_parser_refuses_what_the_form_refuses(tmp_path: Path) -> None:
    for text in ("", "0", "999999", "1.5", "x"):
        with pytest.raises(InvalidLoraResizeForm):
            lora_resize_args(base(tmp_path, rank=text))
    for method, param in (("sv_ratio", "1"), ("sv_fro", "1.5"), ("sv_knee", "0")):
        form = base(tmp_path, rank="8", rank_method=method, rank_param=param)
        with pytest.raises(InvalidLoraResizeForm):
            lora_resize_args(form)
        with pytest.raises(SystemExit):
            parse_with_the_real_parser(
                (
                    "lora-resize",
                    "--out=/x.safetensors",
                    "--rank=8",
                    f"--rank-method={method}",
                    f"--rank-param={param}",
                    "--",
                    "/a.safetensors",
                )
            )


def test_a_missing_lora_or_output_is_told(tmp_path: Path) -> None:
    assert "no LoRA to resize" in refused(base(tmp_path, lora="  "), "lora")
    assert "no output file" in refused(base(tmp_path, out="  "), "out")


def test_the_rank_options_that_cannot_be_written_are_told(tmp_path: Path) -> None:
    assert "fixed rank method needs a rank" in refused(base(tmp_path, rank=""), "rank")
    assert "Advanced mode" in refused(base(tmp_path, rank=""), "rank")
    assert "whole number" in refused(base(tmp_path, rank="x"), "rank")
    assert f"1 to {MAX_LORA_RANK}" in refused(base(tmp_path, rank="0"), "rank")
    assert "whole number" in refused(base(tmp_path, rank="x", rank_method="sv_fro"), "rank")
    assert "not a rank method" in refused(base(tmp_path, rank_method="sv_magic"), "rank-method")
    dynamic = base(tmp_path, rank="", rank_method="sv_fro")
    assert "needs a number" in refused(dynamic, "rank-param")
    assert "written with a point" in refused(replace(dynamic, rank_param="0,9"), "rank-param")
    assert "written with a point" in refused(replace(dynamic, rank_param="1e999"), "rank-param")
    assert "above 0 and at most 1" in refused(replace(dynamic, rank_param="2"), "rank-param")


def test_a_rank_number_of_thousands_of_digits_is_refused_not_a_crash(tmp_path: Path) -> None:
    dynamic = base(tmp_path, rank="", rank_method="sv_fro")
    long_number = "0." + "9" * (MAX_PARAM_CHARS + 1)

    assert "written with a point" in refused(replace(dynamic, rank_param=long_number), "rank-param")
    assert "written with a point" in refused(replace(dynamic, rank_param="9" * 5000), "rank-param")
    assert "whole number" in refused(base(tmp_path, rank="9" * 5000), "rank")
    assert lora_resize_args(replace(dynamic, rank_param="0." + "9" * 10))


def test_a_generation_is_one_the_core_knows_or_automatic() -> None:
    assert parse_made_for("") is None and parse_made_for("  ") is None
    assert [parse_made_for(str(blocks)) for blocks in GENERATIONS] == list(GENERATIONS)
    assert parse_made_for(" 40 ") == 40


@pytest.mark.parametrize("text", ["30", "x", "-28", "28.0", "9" * 5000, "0" * 5000 + "28"])
def test_a_text_that_is_not_a_generation_is_refused(text: str) -> None:
    with pytest.raises(InvalidLoraResizeForm, match="must be 28, 40 or 52") as caught:
        parse_made_for(text)

    assert caught.value.field == "source-blocks"


def test_a_bad_generation_is_refused_in_the_form(tmp_path: Path) -> None:
    assert "must be 28, 40 or 52" in refused(base(tmp_path, source_blocks="30"), "source-blocks")


def test_an_unknown_metadata_format_or_precision_is_refused(tmp_path: Path) -> None:
    assert "not a metadata mode" in refused(base(tmp_path, metadata="some"), "metadata")
    assert "not a LoRA format" in refused(base(tmp_path, file_format="loha"), "format")
    assert "not a precision" in refused(base(tmp_path, precision="fp8"), "precision")


def test_the_targets_and_the_job_label(tmp_path: Path) -> None:
    form = base(tmp_path, csv=f" {tmp_path / 'table.csv'} ")

    assert lora_resize_target(form) == tmp_path / "out.safetensors"
    assert lora_resize_target(replace(form, out=" ")) is None
    assert lora_resize_csv(form) == tmp_path / "table.csv"
    assert lora_resize_csv(replace(form, csv="  ")) is None
    assert lora_resize_job(form).label == "Resize LoRA into out.safetensors"
    assert lora_resize_job(form, check=True).label == "Check the LoRA resize into out.safetensors"
    assert lora_resize_job(form, check=True).args == lora_resize_args(form, check=True)
