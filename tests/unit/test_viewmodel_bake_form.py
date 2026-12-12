"""The Bake form as a command: the arguments it makes, and that the real parser takes them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli
from anima_merger.cli_lora_groups import GROUPS_DEST, LoraGroup
from anima_merger.cli_parsers import KEEP_PRECISION as CLI_KEEP
from anima_merger.cli_parsers import PRECISIONS as CLI_PRECISIONS
from anima_merger.cli_parsers import check_operation_args
from anima_merger.core.source_limits import MAX_BAKE_LORAS
from anima_merger.jobs.spec import KNOWN_COMMANDS
from anima_merger.viewmodel.bake_form import (
    MAX_LORAS,
    BakeForm,
    BakeLoraRow,
    InvalidBakeForm,
    bake_args,
    bake_job,
    bake_target,
    parse_source_blocks,
    parse_strength,
    strength_is_default,
    weights_is_default,
)
from anima_merger.viewmodel.merge_form import KEEP_PRECISION, PRECISIONS


def base(tmp_path: Path, **changes: Any) -> BakeForm:
    form = BakeForm(
        checkpoint=str(tmp_path / "ckpt.safetensors"),
        loras=(BakeLoraRow(str(tmp_path / "one.safetensors")),),
        out=str(tmp_path / "out.safetensors"),
    )
    return replace(form, **changes)


def parse_with_the_real_parser(args: tuple[str, ...]) -> Any:
    """The same path the command line takes: the parsers, then the checks of the LoRA groups."""
    parser, _, _, operations = cli.build_parsers()
    namespace = parser.parse_args(["--events", *args])
    check_operation_args(namespace, operations)
    return namespace


def groups_of(args: tuple[str, ...]) -> tuple[LoraGroup, ...]:
    groups: tuple[LoraGroup, ...] = getattr(parse_with_the_real_parser(args), GROUPS_DEST)
    return groups


def test_the_values_are_the_ones_of_the_command_line() -> None:
    assert PRECISIONS == CLI_PRECISIONS and KEEP_PRECISION == CLI_KEEP
    assert MAX_LORAS == MAX_BAKE_LORAS


def test_the_command_is_a_known_one() -> None:
    assert bake_args(base(Path("/x")))[0] in KNOWN_COMMANDS


def test_a_plain_bake_is_the_output_the_lora_and_the_checkpoint_after_two_dashes(
    tmp_path: Path,
) -> None:
    assert bake_args(base(tmp_path)) == (
        "bake",
        f"--out={tmp_path / 'out.safetensors'}",
        f"--lora={tmp_path / 'one.safetensors'}",
        "--",
        str(tmp_path / "ckpt.safetensors"),
    )


def test_the_check_adds_only_the_check_flag(tmp_path: Path) -> None:
    form = base(tmp_path)

    assert bake_args(form, check=True) == (
        *bake_args(form)[:-2],
        "--check",
        "--",
        bake_args(form)[-1],
    )


def test_the_paths_are_made_absolute_and_trimmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    form = BakeForm(
        checkpoint=" c.safetensors ",
        loras=(BakeLoraRow(" l.safetensors "),),
        out=" sub/o.safetensors",
        te_dir=" te ",
    )

    args = bake_args(form)

    assert f"--lora={tmp_path / 'l.safetensors'}" in args
    assert f"--out={tmp_path / 'sub' / 'o.safetensors'}" in args
    assert f"--te-dir={tmp_path / 'te'}" in args
    assert args[-1] == str(tmp_path / "c.safetensors")


def test_a_path_that_starts_with_a_dash_is_data_not_an_option(tmp_path: Path) -> None:
    form = base(tmp_path, checkpoint="-ckpt.safetensors", loras=(BakeLoraRow("-l.safetensors"),))

    args = bake_args(form)

    assert args[-2:] == ("--", str(Path("-ckpt.safetensors").absolute()))
    assert groups_of(args)[0].path == Path("-l.safetensors").absolute()


def test_spaces_and_quotes_in_a_name_stay_one_argument(tmp_path: Path) -> None:
    name = tmp_path / "my \"lora\" 'x'.safetensors"
    form = base(tmp_path, loras=(BakeLoraRow(str(name)),))

    assert groups_of(bake_args(form))[0].path == name


def test_options_that_keep_their_default_are_not_written(tmp_path: Path) -> None:
    row = BakeLoraRow(str(tmp_path / "l.safetensors"), strength="1.0", weights="global=1")

    args = bake_args(base(tmp_path, loras=(row,)))

    assert not any(arg.startswith(("--strength", "--weights", "--source-blocks")) for arg in args)
    assert not any(arg.startswith(("--precision", "--te-dir")) for arg in args)
    assert "--keep-prefix" not in args and "--no-hash" not in args


def test_each_lora_group_is_its_lora_then_only_its_non_default_options(tmp_path: Path) -> None:
    rows = (
        BakeLoraRow(str(tmp_path / "a.safetensors"), strength="0.8", weights="global=0.5"),
        BakeLoraRow(str(tmp_path / "b.safetensors")),
        BakeLoraRow(str(tmp_path / "c.safetensors"), source_blocks="40"),
    )

    args = bake_args(base(tmp_path, loras=rows))

    assert args[2:] == (
        f"--lora={tmp_path / 'a.safetensors'}",
        "--strength=0.8",
        "--weights=global=0.5",
        f"--lora={tmp_path / 'b.safetensors'}",
        f"--lora={tmp_path / 'c.safetensors'}",
        "--source-blocks=40",
        "--",
        str(tmp_path / "ckpt.safetensors"),
    )


def test_the_other_options_are_written_when_chosen(tmp_path: Path) -> None:
    form = base(tmp_path, precision="bf16", keep_prefix=True, no_hash=True, te_dir=str(tmp_path))

    args = bake_args(form)

    assert "--precision=bf16" in args and "--keep-prefix" in args and "--no-hash" in args
    assert f"--te-dir={tmp_path}" in args


@pytest.mark.parametrize("text", ["-0.5", "1e-05", "0.8", "2", "-3", "0", "0.0001"])
def test_the_real_parser_reads_back_the_strength(tmp_path: Path, text: str) -> None:
    row = BakeLoraRow(str(tmp_path / "l.safetensors"), strength=text)

    group = groups_of(bake_args(base(tmp_path, loras=(row,))))[0]

    assert group.strength == (None if float(text) == 1.0 else float(text))


def test_a_negative_strength_is_one_argument_not_an_option(tmp_path: Path) -> None:
    row = BakeLoraRow(str(tmp_path / "l.safetensors"), strength="-0.5")

    assert "--strength=-0.5" in bake_args(base(tmp_path, loras=(row,)))


@pytest.mark.parametrize("precision", [KEEP_PRECISION, *PRECISIONS])
def test_the_real_parser_takes_every_precision(tmp_path: Path, precision: str) -> None:
    namespace = parse_with_the_real_parser(bake_args(base(tmp_path, precision=precision)))

    assert namespace.precision == precision


@pytest.mark.parametrize("flag", ["keep_prefix", "no_hash"])
def test_the_real_parser_takes_every_flag(tmp_path: Path, flag: str) -> None:
    namespace = parse_with_the_real_parser(bake_args(base(tmp_path, **{flag: True})))
    plain = parse_with_the_real_parser(bake_args(base(tmp_path)))

    assert getattr(namespace, flag) is True and getattr(plain, flag) is False


def test_the_real_parser_reads_back_weights_blocks_te_dir_and_the_check(tmp_path: Path) -> None:
    text = "global=0.25, blocks.0-5=0.8"
    row = BakeLoraRow(str(tmp_path / "l.safetensors"), weights=text, source_blocks="28")
    form = base(tmp_path, loras=(row,), te_dir=str(tmp_path))

    namespace = parse_with_the_real_parser(bake_args(form, check=True))

    (group,) = getattr(namespace, GROUPS_DEST)
    assert (group.weights, group.source_blocks) == (text, 28)
    assert namespace.te_dir == tmp_path and namespace.check is True
    assert namespace.checkpoint == tmp_path / "ckpt.safetensors"
    assert namespace.out == tmp_path / "out.safetensors"


@pytest.mark.parametrize("count", [1, 2, MAX_LORAS])
def test_the_real_parser_reads_back_every_group_in_order(tmp_path: Path, count: int) -> None:
    rows = tuple(
        BakeLoraRow(str(tmp_path / f"l{n}.safetensors"), strength=str(n / 10), source_blocks="28")
        for n in range(1, count + 1)
    )

    groups = groups_of(bake_args(base(tmp_path, loras=rows)))

    assert [g.path.name for g in groups] == [f"l{n}.safetensors" for n in range(1, count + 1)]
    assert [g.strength for g in groups] == [
        None if n == 10 else n / 10 for n in range(1, count + 1)
    ]


def test_more_loras_than_a_bake_takes_are_refused_by_the_form(tmp_path: Path) -> None:
    rows = tuple(BakeLoraRow(str(tmp_path / f"{n}.safetensors")) for n in range(MAX_LORAS + 1))

    with pytest.raises(InvalidBakeForm, match=str(MAX_LORAS)) as caught:
        bake_args(base(tmp_path, loras=rows))

    assert caught.value.field == "loras"


def test_the_target_is_the_absolute_output_of_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    form = base(tmp_path, out="  sub/result.safetensors ")

    target = bake_target(form)
    args = bake_args(form)
    monkeypatch.chdir("/")

    assert target == tmp_path / "sub" / "result.safetensors"
    assert f"--out={target}" in args
    assert bake_target(replace(form, out="  ")) is None


def test_the_job_has_a_label_with_the_output_name(tmp_path: Path) -> None:
    form = base(tmp_path)

    assert bake_job(form).label == "Bake into out.safetensors"
    assert bake_job(form, check=True).label == "Check the bake into out.safetensors"
    assert bake_job(form).args == bake_args(form)


@pytest.mark.parametrize(
    ("changes", "field", "words"),
    [
        ({"checkpoint": " "}, "checkpoint", "Choose the checkpoint"),
        ({"loras": ()}, "loras", "at least one LoRA"),
        ({"loras": (BakeLoraRow(""),)}, "lora-0", "LoRA 1"),
        ({"out": ""}, "out", "no output file"),
        (
            {"loras": (BakeLoraRow("a", strength="0,5"),)},
            "lora-0-strength",
            "LoRA 1",
        ),
        (
            {"loras": (BakeLoraRow("a", source_blocks="30"),)},
            "lora-0-source-blocks",
            "28, 40 or 52",
        ),
    ],
)
def test_a_form_that_cannot_make_a_command_says_what_to_do_and_where(
    tmp_path: Path, changes: dict[str, Any], field: str, words: str
) -> None:
    with pytest.raises(InvalidBakeForm, match=words) as caught:
        bake_args(base(tmp_path, **changes))

    assert caught.value.field == field


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("", None),
        ("  ", None),
        ("1", 1.0),
        (" -0.5 ", -0.5),
        ("1e-05", 1e-05),
        ("2", 2.0),
        ("+1.5", 1.5),
        (".5", 0.5),
        ("5.", 5.0),
        ("1E3", 1000.0),
    ],
)
def test_a_strength_is_read_as_a_number_or_nothing(text: str, value: float | None) -> None:
    assert parse_strength(text, "lora-0-strength", 1) == value


@pytest.mark.parametrize(
    "text",
    [
        "0,5",
        "abc",
        "nan",
        "inf",
        "-inf",
        "1/2",
        "٣",
        "1_0",
        "1__0",
        "0x10",
        "1e",
        "--1",
        "1 0",
        "infinity",
    ],
)
def test_a_strength_that_is_not_a_finite_number_is_refused_with_what_to_do(text: str) -> None:
    with pytest.raises(InvalidBakeForm, match="point") as caught:
        parse_strength(text, "lora-1-strength", 2)

    assert caught.value.field == "lora-1-strength" and "LoRA 2" in str(caught.value)


@pytest.mark.parametrize(("text", "value"), [("", None), (" 28", 28), ("40", 40), ("52 ", 52)])
def test_the_source_blocks_are_a_known_generation_or_nothing(text: str, value: int | None) -> None:
    assert parse_source_blocks(text, "lora-0-source-blocks", 1) == value


@pytest.mark.parametrize("text", ["30", "28.0", "abc", "-28", "0", "1_00"])
def test_other_source_blocks_are_refused(text: str) -> None:
    with pytest.raises(InvalidBakeForm, match="28, 40 or 52"):
        parse_source_blocks(text, "lora-0-source-blocks", 1)


def test_the_defaults_are_told() -> None:
    assert strength_is_default("") and strength_is_default(" 1.0 ")
    assert not strength_is_default("0.5") and not strength_is_default("abc")
    assert weights_is_default("") and weights_is_default(" global=1 ")
    assert not weights_is_default("global=0.5")


@pytest.mark.parametrize("text", ["global=1.0", "global = 1", "global=1.00"])
def test_the_default_weights_in_any_spelling_are_the_default(text: str) -> None:
    assert weights_is_default(text)


@pytest.mark.parametrize("text", ["global=1, blocks.0=0", "global=x", "global=0.5", "global=1,"])
def test_other_weights_are_not_the_default(text: str) -> None:
    assert not weights_is_default(text)


def test_the_default_strength_is_the_one_of_the_command() -> None:
    from anima_merger.cli_lora_entries import DEFAULT_STRENGTH as CLI_DEFAULT
    from anima_merger.viewmodel.bake_form import DEFAULT_STRENGTH

    assert DEFAULT_STRENGTH == CLI_DEFAULT
    assert not strength_is_default("1_0") and not strength_is_default("1e0x")
