"""The Fix conflict form as a command: the arguments it makes, and the real parser takes them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli
from anima_merger.cli_compat_fix_parser import FIX_METADATA_MODES, SIDES
from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_parsers import KEEP_PRECISION as CLI_KEEP
from anima_merger.cli_parsers import check_operation_args
from anima_merger.core.compat_fix_thresholds import MAX_FIX_RANK
from anima_merger.jobs.spec import KNOWN_COMMANDS
from anima_merger.viewmodel.compat_fix_form import (
    ALL_DIRECTIONS,
    DEFAULT_AMOUNT,
    DEFAULT_METADATA,
    DEFAULT_SIDE,
    KEEP_PRECISION,
    METADATA_MODES,
    PRECISIONS,
    CompatFixForm,
    InvalidCompatFixForm,
    compat_fix_args,
    compat_fix_job,
    compat_fix_json,
    compat_fix_target,
    parse_amount,
    parse_blocks,
    parse_directions,
)


def base(tmp_path: Path, **changes: Any) -> CompatFixForm:
    form = CompatFixForm(
        reference=str(tmp_path / "keep.safetensors"),
        fix=str(tmp_path / "fix.safetensors"),
        out=str(tmp_path / "out.safetensors"),
    )
    return replace(form, **changes)


def parse_with_the_real_parser(args: tuple[str, ...]) -> Any:
    parser, _, _, operations = cli.build_parsers()
    namespace = parser.parse_args(["--events", *args])
    check_operation_args(namespace, operations)
    return namespace


def refused(form: CompatFixForm, field: str) -> str:
    with pytest.raises(InvalidCompatFixForm) as caught:
        compat_fix_args(form)
    assert caught.value.field == field
    return str(caught.value)


def test_the_choices_are_the_ones_of_the_command() -> None:
    assert "compat-fix" in KNOWN_COMMANDS
    assert METADATA_MODES == FIX_METADATA_MODES and DEFAULT_METADATA == "first"
    assert PRECISIONS == LORA_PRECISIONS and KEEP_PRECISION == CLI_KEEP
    assert DEFAULT_SIDE == SIDES[0] == "output"
    assert DEFAULT_AMOUNT == "1"


def test_the_default_form_gives_the_three_files_and_the_amount(tmp_path: Path) -> None:
    args = compat_fix_args(base(tmp_path))

    assert args == (
        "compat-fix",
        f"--keep={tmp_path / 'keep.safetensors'}",
        f"--fix={tmp_path / 'fix.safetensors'}",
        f"--out={tmp_path / 'out.safetensors'}",
        "--amount=1.0",
    )
    namespace = parse_with_the_real_parser(args)
    assert namespace.keep == tmp_path / "keep.safetensors"
    assert namespace.fix == tmp_path / "fix.safetensors"
    assert namespace.amount == 1.0 and namespace.directions == "all"
    assert namespace.blocks is None and namespace.side == "output"
    assert not namespace.check and namespace.json is None


def test_every_advanced_option_reaches_the_command(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        amount="0.33",
        side="input",
        directions="4",
        blocks="0-3, 20",
        precision="fp32",
        metadata="minimal",
        no_hash=True,
        reference_blocks="28",
        fix_blocks="28",
        json=str(tmp_path / "report.json"),
    )

    namespace = parse_with_the_real_parser(compat_fix_args(form))

    assert namespace.amount == pytest.approx(0.33)
    assert namespace.side == "input" and namespace.directions == 4
    assert namespace.blocks == frozenset({0, 1, 2, 3, 20})
    assert namespace.precision == "fp32" and namespace.metadata == "minimal"
    assert namespace.no_hash
    assert namespace.keep_source_blocks == 28 and namespace.fix_source_blocks == 28
    assert namespace.json == tmp_path / "report.json"


def test_a_check_has_check_and_never_the_json(tmp_path: Path) -> None:
    form = base(tmp_path, json=str(tmp_path / "report.json"))

    args = compat_fix_args(form, check=True)

    assert args[-1] == "--check"
    assert not any(arg.startswith("--json") for arg in args)
    assert parse_with_the_real_parser(args).json is None


def test_relative_paths_are_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    form = CompatFixForm(
        reference="a.safetensors", fix="b.safetensors", out="o.safetensors", json="r.json"
    )

    args = compat_fix_args(form)

    assert f"--keep={tmp_path / 'a.safetensors'}" in args
    assert f"--fix={tmp_path / 'b.safetensors'}" in args
    assert compat_fix_target(form) == tmp_path / "o.safetensors"
    assert compat_fix_json(form) == tmp_path / "r.json"


def test_no_json_and_no_target_when_the_fields_are_empty() -> None:
    assert compat_fix_json(CompatFixForm()) is None
    assert compat_fix_target(CompatFixForm(out="  ")) is None


def test_a_value_that_starts_with_a_dash_stays_a_value(tmp_path: Path) -> None:
    form = base(tmp_path, out="-o.safetensors")

    assert parse_with_the_real_parser(compat_fix_args(form)).out.name == "-o.safetensors"


@pytest.mark.parametrize(
    ("changes", "field", "words"),
    [
        ({"reference": " "}, "reference", "no reference LoRA"),
        ({"fix": ""}, "fix", "no LoRA to fix"),
        ({"out": ""}, "out", "no output file"),
        ({"amount": "2"}, "amount", "from 0 to 1"),
        ({"directions": "0"}, "directions", f"from 1 to {MAX_FIX_RANK}"),
        ({"blocks": "9-3"}, "blocks", "for example 0-13,20"),
        ({"side": "both"}, "side", "is not a side"),
        ({"metadata": "none"}, "metadata", "is not a metadata mode"),
        ({"precision": "fp8"}, "precision", "is not a precision"),
        ({"reference_blocks": "30"}, "reference-blocks", "field Reference made for"),
        ({"fix_blocks": "x"}, "fix-blocks", "field LoRA to fix made for"),
    ],
)
def test_what_cannot_be_written_is_refused_with_its_field(
    tmp_path: Path, changes: dict[str, str], field: str, words: str
) -> None:
    assert words in refused(base(tmp_path, **changes), field)


def test_the_job_label_names_the_output(tmp_path: Path) -> None:
    form = base(tmp_path)

    assert compat_fix_job(form).label == "Fix the conflict into out.safetensors"
    assert compat_fix_job(form, check=True).label == "Check the conflict fix into out.safetensors"
    assert compat_fix_job(form, check=True).args[-1] == "--check"


@pytest.mark.parametrize(
    ("text", "value"),
    [("1", 1.0), (" 0.5 ", 0.5), ("0", 0.0), ("-0", 0.0), (".33", 0.33), ("1.0", 1.0)],
)
def test_the_amount_is_a_number_from_0_to_1(text: str, value: float) -> None:
    assert parse_amount(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "1.5", "-0.1", "nan", "inf", "a", "1e999", "١", "x" * 500])
def test_an_amount_outside_0_to_1_is_refused(text: str) -> None:
    with pytest.raises(InvalidCompatFixForm) as caught:
        parse_amount(text)
    assert caught.value.field == "amount"
    assert "0.33" in str(caught.value)  # the soft projection of the paper is suggested
    assert len(str(caught.value)) < 600  # a long value is shortened


@pytest.mark.parametrize(
    ("text", "value"),
    [("", ALL_DIRECTIONS), (" all ", ALL_DIRECTIONS), ("ALL", ALL_DIRECTIONS), ("4", 4)],
)
def test_the_directions_are_all_or_a_whole_number(text: str, value: object) -> None:
    assert parse_directions(text) == value


@pytest.mark.parametrize("text", ["0", "-1", "2.5", str(MAX_FIX_RANK + 1), "many", "9" * 5000])
def test_directions_out_of_range_are_refused(text: str) -> None:
    with pytest.raises(InvalidCompatFixForm) as caught:
        parse_directions(text)
    assert caught.value.field == "directions"


@pytest.mark.parametrize(
    ("text", "value"),
    [("", None), ("  ", None), ("3", frozenset({3})), ("0-2,5", frozenset({0, 1, 2, 5}))],
)
def test_the_blocks_are_numbers_and_ranges(text: str, value: frozenset[int] | None) -> None:
    assert parse_blocks(text) == value


@pytest.mark.parametrize("text", ["a", "3-1", "1,,2", "-2", "60", "1-x"])
def test_blocks_that_are_not_a_list_are_refused(text: str) -> None:
    with pytest.raises(InvalidCompatFixForm) as caught:
        parse_blocks(text)
    assert caught.value.field == "blocks"
    assert "empty" in str(caught.value)  # it says how to correct every block
