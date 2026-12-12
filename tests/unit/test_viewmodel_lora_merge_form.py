"""The Merge LoRA form as a command: the arguments it makes, and that the real parser takes them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli
from anima_merger.cli_lora_groups import GROUPS_DEST, LoraGroup
from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_parsers import KEEP_PRECISION as CLI_KEEP
from anima_merger.cli_parsers import LORA_FORMATS as CLI_FORMATS
from anima_merger.cli_parsers import check_operation_args
from anima_merger.cli_rank_options import RANK_METHODS as CLI_METHODS
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.lora_merge_request import MergeMode, MetadataMode
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from anima_merger.jobs.spec import KNOWN_COMMANDS
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.lora_merge_form import (
    DEFAULT_FORMAT,
    DEFAULT_METADATA,
    DEFAULT_MODE,
    FIXED_METHOD,
    KEEP_PRECISION,
    LORA_FORMATS,
    MAX_LORAS,
    MERGE_MODES,
    METADATA_MODES,
    PRECISIONS,
    RANK_METHODS,
    InvalidLoraMergeForm,
    LoraMergeForm,
    lora_merge_args,
    lora_merge_job,
    lora_merge_target,
    parse_rank,
    parse_rank_param,
    rank_param_problem,
)


def base(tmp_path: Path, **changes: Any) -> LoraMergeForm:
    form = LoraMergeForm(
        loras=(
            BakeLoraRow(str(tmp_path / "one.safetensors")),
            BakeLoraRow(str(tmp_path / "two.safetensors")),
        ),
        out=str(tmp_path / "out.safetensors"),
    )
    return replace(form, **changes)


def parse_with_the_real_parser(args: tuple[str, ...]) -> Any:
    parser, _, _, operations = cli.build_parsers()
    namespace = parser.parse_args(["--events", *args])
    check_operation_args(namespace, operations)
    return namespace


def refused(form: LoraMergeForm, field: str) -> str:
    with pytest.raises(InvalidLoraMergeForm) as caught:
        lora_merge_args(form)
    assert caught.value.field == field
    return str(caught.value)


def test_the_values_are_the_ones_of_the_command_line() -> None:
    assert MAX_LORAS == MAX_MERGE_LORAS
    assert KEEP_PRECISION == CLI_KEEP and LORA_FORMATS == CLI_FORMATS
    assert PRECISIONS == LORA_PRECISIONS and RANK_METHODS == CLI_METHODS
    assert tuple(mode.value for mode in MergeMode) == MERGE_MODES
    assert tuple(mode.value for mode in MetadataMode) == METADATA_MODES
    assert (DEFAULT_MODE, DEFAULT_METADATA, DEFAULT_FORMAT) == ("concat", "merged", "kohya")


def test_the_command_is_a_known_one(tmp_path: Path) -> None:
    assert lora_merge_args(base(tmp_path))[0] in KNOWN_COMMANDS


def test_the_simple_form_is_the_output_and_one_group_per_lora(tmp_path: Path) -> None:
    form = base(tmp_path)

    args = lora_merge_args(form)

    assert args == (
        "lora-merge",
        f"--out={tmp_path / 'out.safetensors'}",
        f"--lora={tmp_path / 'one.safetensors'}",
        f"--lora={tmp_path / 'two.safetensors'}",
    )
    assert "--check" not in args and "--" not in args
    assert lora_merge_args(form, check=True)[-1] == "--check"


def test_the_default_values_write_nothing(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        mode="concat",
        metadata="merged",
        file_format="kohya",
        precision="keep",
        rank="64",  # kept for the svd mode: not sent with concat
        rank_method="sv_fro",
        rank_param="0.9",
    )

    assert lora_merge_args(form) == lora_merge_args(base(tmp_path))


def test_every_option_is_written_in_the_order_of_the_page(tmp_path: Path) -> None:
    rows = (
        BakeLoraRow(str(tmp_path / "one.safetensors"), strength="0.8"),
        BakeLoraRow(
            str(tmp_path / "two.safetensors"),
            strength="-0.5",
            weights="global=0.5",
            source_blocks="40",
        ),
    )
    form = base(
        tmp_path,
        loras=rows,
        mode="svd",
        rank="32",
        rank_method="sv_cumulative",
        rank_param="0.95",
        no_te=True,
        metadata="minimal",
        file_format="peft",
        precision="bf16",
        no_hash=True,
    )

    assert lora_merge_args(form, check=True) == (
        "lora-merge",
        f"--out={tmp_path / 'out.safetensors'}",
        f"--lora={tmp_path / 'one.safetensors'}",
        "--strength=0.8",
        f"--lora={tmp_path / 'two.safetensors'}",
        "--strength=-0.5",
        "--weights=global=0.5",
        "--source-blocks=40",
        "--mode=svd",
        "--rank=32",
        "--rank-method=sv_cumulative",
        "--rank-param=0.95",
        "--no-te",
        "--metadata=minimal",
        "--format=peft",
        "--precision=bf16",
        "--no-hash",
        "--check",
    )


def test_the_fixed_method_sends_the_rank_alone(tmp_path: Path) -> None:
    form = base(tmp_path, mode="svd", rank="16", rank_method="fixed", rank_param="0.5")

    assert lora_merge_args(form)[-2:] == ("--mode=svd", "--rank=16")


@pytest.mark.parametrize(
    "form_changes",
    [
        {},
        {"mode": "svd", "rank": "8"},
        {"mode": "svd", "rank": "64", "rank_method": "sv_ratio", "rank_param": "2"},
        {"mode": "svd", "rank": "64", "rank_method": "sv_cumulative", "rank_param": "1"},
        {"mode": "svd", "rank": "64", "rank_method": "sv_fro", "rank_param": ".5"},
        {"mode": "svd", "rank": "64", "rank_method": "sv_knee", "rank_param": "1e-3"},
        {"no_te": True, "metadata": "first", "file_format": "peft", "precision": "fp16"},
        {"metadata": "all", "precision": "fp32", "no_hash": True},
    ],
)
def test_the_real_parser_takes_what_the_form_writes(
    tmp_path: Path, form_changes: dict[str, Any]
) -> None:
    rows = (
        BakeLoraRow(str(tmp_path / "one.safetensors"), strength="0.8"),
        BakeLoraRow(str(tmp_path / "two.safetensors"), weights="global=0.5", source_blocks="28"),
    )
    form = base(tmp_path, loras=rows, **form_changes)

    namespace = parse_with_the_real_parser(lora_merge_args(form, check=True))

    groups: tuple[LoraGroup, ...] = getattr(namespace, GROUPS_DEST)
    assert [(g.path.name, g.strength, g.weights, g.source_blocks) for g in groups] == [
        ("one.safetensors", 0.8, None, None),
        ("two.safetensors", None, "global=0.5", 28),
    ]
    assert namespace.check and namespace.mode == form.mode
    assert namespace.precision == form.precision
    assert namespace.format == form.file_format and namespace.metadata == form.metadata
    assert namespace.no_te == form.no_te and namespace.no_hash == form.no_hash
    if form.mode == "svd":
        assert namespace.rank == int(form.rank)
        method = None if form.rank_method == FIXED_METHOD else form.rank_method
        assert namespace.rank_method == method
        assert namespace.rank_param == (float(form.rank_param) if method else None)


def test_the_real_parser_refuses_what_the_form_refuses(tmp_path: Path) -> None:
    for text in ("", "0", "999999", "1.5", "x"):
        with pytest.raises(InvalidLoraMergeForm):
            lora_merge_args(base(tmp_path, mode="svd", rank=text))
    for method, param in (("sv_ratio", "1"), ("sv_fro", "1.5"), ("sv_knee", "0")):
        form = base(tmp_path, mode="svd", rank="8", rank_method=method, rank_param=param)
        with pytest.raises(InvalidLoraMergeForm):
            lora_merge_args(form)
        with pytest.raises(SystemExit):
            parse_with_the_real_parser(
                (
                    "lora-merge",
                    "--out=/x.safetensors",
                    "--lora=/a.safetensors",
                    "--mode=svd",
                    "--rank=8",
                    f"--rank-method={method}",
                    f"--rank-param={param}",
                )
            )


def test_a_missing_lora_output_or_too_many_loras_are_told(tmp_path: Path) -> None:
    assert "Add at least one LoRA" in refused(base(tmp_path, loras=()), "loras")
    assert "no output file" in refused(base(tmp_path, out="  "), "out")
    many = (BakeLoraRow("/a.safetensors"),) * (MAX_LORAS + 1)
    text = refused(base(tmp_path, loras=many), "loras")
    assert f"{MAX_LORAS + 1} LoRAs" in text and f"at most {MAX_LORAS}" in text
    assert lora_merge_args(base(tmp_path, loras=many[:MAX_LORAS]))


def test_a_lora_row_that_cannot_be_written_names_its_field(tmp_path: Path) -> None:
    rows: tuple[BakeLoraRow, ...] = (BakeLoraRow(str(tmp_path / "a.safetensors")), BakeLoraRow(""))
    assert "LoRA 2 has no file" in refused(base(tmp_path, loras=rows), "lora-1")
    rows = (BakeLoraRow("/a.safetensors", strength="0,5"),)
    assert "strength of LoRA 1" in refused(base(tmp_path, loras=rows), "lora-0-strength")
    rows = (BakeLoraRow("/a.safetensors", source_blocks="30"),)
    assert "generation of LoRA 1" in refused(base(tmp_path, loras=rows), "lora-0-source-blocks")


def test_the_svd_options_that_cannot_be_written_are_told(tmp_path: Path) -> None:
    svd = {"mode": "svd"}
    assert "needs a rank" in refused(base(tmp_path, **svd), "rank")
    assert "whole number" in refused(base(tmp_path, rank="x", **svd), "rank")
    assert f"1 to {MAX_LORA_RANK}" in refused(base(tmp_path, rank="0", **svd), "rank")
    method = base(tmp_path, rank="8", rank_method="sv_magic", **svd)
    assert "not a rank method" in refused(method, "rank-method")
    dynamic = base(tmp_path, rank="8", rank_method="sv_fro", **svd)
    assert "needs a number" in refused(dynamic, "rank-param")
    assert "written with a point" in refused(replace(dynamic, rank_param="0,9"), "rank-param")
    assert "written with a point" in refused(replace(dynamic, rank_param="1e999"), "rank-param")
    assert "above 0 and at most 1" in refused(replace(dynamic, rank_param="2"), "rank-param")


def test_an_unknown_mode_metadata_format_or_precision_is_refused(tmp_path: Path) -> None:
    assert "not a mode" in refused(base(tmp_path, mode="sum"), "mode")
    assert "not a metadata mode" in refused(base(tmp_path, metadata="some"), "metadata")
    assert "not a LoRA format" in refused(base(tmp_path, file_format="loha"), "format")
    assert "not a precision" in refused(base(tmp_path, precision="fp8"), "precision")


def test_parsing_a_rank_and_a_parameter() -> None:
    assert parse_rank(" 32 ") == 32 and parse_rank(str(MAX_LORA_RANK)) == MAX_LORA_RANK
    assert parse_rank_param(" 0.95 ") == 0.95 and parse_rank_param("2") == 2.0
    assert rank_param_problem("sv_ratio", 2.0) is None
    assert rank_param_problem("sv_ratio", 1.0) is not None
    assert "above 1" in str(rank_param_problem("sv_ratio", 0.5))
    assert "must be above 0. Type" in str(rank_param_problem("sv_knee", 0.0))


def test_the_target_and_the_job_label(tmp_path: Path) -> None:
    form = base(tmp_path)

    assert lora_merge_target(form) == tmp_path / "out.safetensors"
    assert lora_merge_target(replace(form, out=" ")) is None
    assert lora_merge_job(form).label == "Merge LoRAs into out.safetensors"
    assert lora_merge_job(form, check=True).label == "Check the LoRA merge into out.safetensors"
    assert lora_merge_job(form, check=True).args == lora_merge_args(form, check=True)


def test_a_rank_of_thousands_of_digits_is_out_of_range_not_a_crash() -> None:
    for text in ("9" * 5000, "0" * 5000 + "8", "1" + "0" * 4300):
        with pytest.raises(InvalidLoraMergeForm, match="whole number from 1 to") as caught:
            parse_rank(text)
        assert caught.value.field == "rank"
    assert parse_rank("0032") == 32


def test_a_rank_parameter_of_thousands_of_digits_or_a_huge_exponent_is_refused() -> None:
    for text in ("9" * 5000, "1e" + "9" * 5000, "1e999", "-" + "9" * 400):
        with pytest.raises(InvalidLoraMergeForm, match="written with a point"):
            parse_rank_param(text)


def test_a_generation_of_thousands_of_digits_is_refused_as_not_a_generation() -> None:
    from anima_merger.viewmodel.bake_form import InvalidBakeForm, parse_source_blocks

    for text in ("9" * 5000, "0" * 5000 + "28"):
        with pytest.raises(InvalidBakeForm, match="must be 28, 40 or 52"):
            parse_source_blocks(text, "f", 1)
    assert parse_source_blocks("028", "f", 1) == 28


def test_a_strength_of_thousands_of_digits_is_refused_not_a_crash() -> None:
    from anima_merger.viewmodel.bake_form import InvalidBakeForm, parse_strength

    for text in ("9" * 5000, "1e" + "9" * 5000):
        with pytest.raises(InvalidBakeForm, match="written with a point"):
            parse_strength(text, "f", 1)
