"""The Extract LoRA form as a command: the arguments it makes, and the real parser takes them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli
from anima_merger.cli_extract_parser import DEFAULT_RANK as CLI_DEFAULT_RANK
from anima_merger.cli_extract_parser import EXTRACT_METHODS as CLI_METHODS
from anima_merger.cli_extract_parser import INCLUDE_GROUPS as CLI_GROUPS
from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_parsers import KEEP_PRECISION as CLI_KEEP
from anima_merger.cli_parsers import LORA_FORMATS as CLI_FORMATS
from anima_merger.cli_parsers import check_operation_args
from anima_merger.core.lora_extract_request import ExtractGroup
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.jobs.spec import KNOWN_COMMANDS
from anima_merger.viewmodel.lora_extract_form import (
    DEFAULT_FORMAT,
    DEFAULT_RANK,
    EXTRACT_METHODS,
    FIXED_METHOD,
    INCLUDE_GROUPS,
    KEEP_PRECISION,
    LORA_FORMATS,
    MAX_PARAM_CHARS,
    PRECISIONS,
    RANK_METHODS,
    InvalidLoraExtractForm,
    LoraExtractForm,
    lora_extract_args,
    lora_extract_csv,
    lora_extract_job,
    lora_extract_target,
    method_choices,
)


def base(tmp_path: Path, **changes: Any) -> LoraExtractForm:
    form = LoraExtractForm(
        base=str(tmp_path / "a.safetensors"),
        tuned=str(tmp_path / "b.safetensors"),
        out=str(tmp_path / "out.safetensors"),
    )
    return replace(form, **changes)


def parse_with_the_real_parser(args: tuple[str, ...]) -> Any:
    parser, _, _, operations = cli.build_parsers()
    namespace = parser.parse_args(["--events", *args])
    check_operation_args(namespace, operations)
    return namespace


def refused(form: LoraExtractForm, field: str) -> str:
    with pytest.raises(InvalidLoraExtractForm) as caught:
        lora_extract_args(form)
    assert caught.value.field == field
    return str(caught.value)


def test_the_values_are_the_ones_of_the_command_line() -> None:
    assert KEEP_PRECISION == CLI_KEEP and LORA_FORMATS == CLI_FORMATS
    assert PRECISIONS == LORA_PRECISIONS and EXTRACT_METHODS == CLI_METHODS
    assert INCLUDE_GROUPS == CLI_GROUPS and DEFAULT_RANK == CLI_DEFAULT_RANK
    assert {group.value for group in ExtractGroup} == {"attn_mlp", *INCLUDE_GROUPS}
    assert (DEFAULT_FORMAT, FIXED_METHOD) == ("kohya", "fixed")
    assert set(EXTRACT_METHODS) < set(RANK_METHODS)


def test_the_command_is_a_known_one(tmp_path: Path) -> None:
    assert lora_extract_args(base(tmp_path))[0] in KNOWN_COMMANDS


def test_the_simple_form_is_the_two_checkpoints_and_the_output(tmp_path: Path) -> None:
    form = base(tmp_path)

    args = lora_extract_args(form)

    assert args == (
        "extract",
        f"--base={tmp_path / 'a.safetensors'}",
        f"--tuned={tmp_path / 'b.safetensors'}",
        f"--out={tmp_path / 'out.safetensors'}",
    )
    assert lora_extract_args(form, check=True) == (*args, "--check")
    assert "--" not in args  # no positional: the two checkpoints are named


def test_relative_paths_are_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    form = LoraExtractForm(base=" a.safetensors ", tuned="b.safetensors", out="o.safetensors")

    args = lora_extract_args(form)

    assert args[1] == f"--base={tmp_path / 'a.safetensors'}"
    assert lora_extract_target(form) == tmp_path / "o.safetensors"
    assert lora_extract_csv(form) is None


def test_every_option_is_written_and_the_real_parser_takes_them(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        rank="128",
        rank_method="sv_fro",
        rank_param="0.95",
        adaln=True,
        llm_adapter=True,
        file_format="peft",
        precision="bf16",
        no_hash=True,
        csv=str(tmp_path / "t.csv"),
    )

    args = lora_extract_args(form)
    parsed = parse_with_the_real_parser(args)

    assert parsed.base == tmp_path / "a.safetensors"
    assert parsed.tuned == tmp_path / "b.safetensors"
    assert (parsed.rank, parsed.rank_method, parsed.rank_param) == (128, "sv_fro", 0.95)
    assert parsed.include == ("adaln", "llm_adapter")
    assert (parsed.format, parsed.precision, parsed.no_hash) == ("peft", "bf16", True)
    assert parsed.csv == tmp_path / "t.csv" and not parsed.check


def test_a_check_leaves_the_table_out_and_the_real_parser_takes_it(tmp_path: Path) -> None:
    form = base(tmp_path, csv=str(tmp_path / "t.csv"))

    args = lora_extract_args(form, check=True)
    parsed = parse_with_the_real_parser(args)

    assert parsed.check and parsed.csv is None
    assert not any(arg.startswith("--csv") for arg in args)


def test_one_group_alone_is_sent(tmp_path: Path) -> None:
    assert "--include=llm_adapter" in lora_extract_args(base(tmp_path, llm_adapter=True))
    assert "--include=adaln" in lora_extract_args(base(tmp_path, adaln=True))


def test_an_empty_rank_is_left_to_the_command_with_every_method(tmp_path: Path) -> None:
    assert not any(a.startswith("--rank") for a in lora_extract_args(base(tmp_path)))
    dynamic = lora_extract_args(base(tmp_path, rank_method="sv_ratio", rank_param="4"))
    assert "--rank-method=sv_ratio" in dynamic and "--rank-param=4.0" in dynamic
    assert not any(a.startswith("--rank=") for a in dynamic)
    assert parse_with_the_real_parser(dynamic).rank is None


def test_the_number_of_a_method_is_not_sent_with_fixed(tmp_path: Path) -> None:
    args = lora_extract_args(base(tmp_path, rank="16", rank_param="0.9"))

    assert "--rank=16" in args and not any(a.startswith("--rank-param") for a in args)
    parse_with_the_real_parser(args)


@pytest.mark.parametrize("method", ["sv_cumulative", "sv_knee"])
def test_a_method_that_needs_the_whole_spectrum_is_refused_with_the_way_out(
    tmp_path: Path, method: str
) -> None:
    text = refused(base(tmp_path, rank_method=method, rank_param="0.9"), "rank-method")

    assert text.startswith(f"{method} cannot be used to extract")
    assert "Resize LoRA page" in text and "128" in text


def test_an_unknown_method_is_refused(tmp_path: Path) -> None:
    text = refused(base(tmp_path, rank_method="best"), "rank-method")

    assert "'best' is not a rank method" in text and "fixed, sv_ratio or sv_fro" in text


def test_the_method_choices_switch_off_the_two_whole_spectrum_methods() -> None:
    choices = method_choices()

    assert [c.value for c in choices] == list(RANK_METHODS)
    assert [c.value for c in choices if c.allowed] == list(EXTRACT_METHODS)
    for choice in choices:
        if not choice.allowed:
            assert choice.reason.startswith(f"{choice.value} cannot be used to extract")
            assert choice.reason.endswith(".")


@pytest.mark.parametrize(
    ("changes", "field", "words"),
    [
        ({"rank": "0"}, "rank", f"from 1 to {MAX_LORA_RANK}"),
        ({"rank": "x"}, "rank", "whole number"),
        ({"rank": str(MAX_LORA_RANK + 1)}, "rank", "whole number"),
        ({"rank_method": "sv_fro"}, "rank-param", "needs a number"),
        ({"rank_method": "sv_fro", "rank_param": "1.5"}, "rank-param", "at most 1"),
        ({"rank_method": "sv_ratio", "rank_param": "1"}, "rank-param", "above 1"),
        (
            {"rank_method": "sv_fro", "rank_param": "1" * (MAX_PARAM_CHARS + 1)},
            "rank-param",
            "point",
        ),
        ({"file_format": "lycoris"}, "format", "is not a LoRA format"),
        ({"precision": "fp8"}, "precision", "is not a precision"),
        ({"base": " "}, "base", "no base checkpoint"),
        ({"tuned": ""}, "tuned", "no tuned checkpoint"),
        ({"out": ""}, "out", "no output file"),
    ],
)
def test_values_that_cannot_be_written_are_refused(
    tmp_path: Path, changes: dict[str, str], field: str, words: str
) -> None:
    assert words in refused(base(tmp_path, **changes), field)


def test_the_job_label_names_the_output(tmp_path: Path) -> None:
    form = base(tmp_path)

    assert lora_extract_job(form).label == "Extract LoRA into out.safetensors"
    assert lora_extract_job(form, check=True).label == (
        "Check the LoRA extraction into out.safetensors"
    )
    assert lora_extract_job(form, check=True).args[-1] == "--check"


def test_the_form_is_not_changed(tmp_path: Path) -> None:
    form = base(tmp_path, adaln=True)

    lora_extract_args(form)

    assert form == base(tmp_path, adaln=True) and form.include() == ("adaln",)
