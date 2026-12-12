"""The Merge form as a command: the arguments it makes, and that the real parser takes them."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli
from anima_merger.cli_merge_usage import check_merge_args
from anima_merger.cli_parsers import KEEP_PRECISION as CLI_KEEP
from anima_merger.cli_parsers import PRECISIONS as CLI_PRECISIONS
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.core.weights_presets import PRESETS
from anima_merger.jobs.spec import KNOWN_COMMANDS
from anima_merger.viewmodel.merge_form import (
    KEEP_PRECISION,
    PRECISIONS,
    InvalidMergeForm,
    MergeForm,
    WeightsChoice,
    WeightsSource,
    merge_args,
    merge_job,
    merge_target,
    parse_bound,
    parse_seed,
    weights_choice,
)


def base(tmp_path: Path, **changes: Any) -> MergeForm:
    form = MergeForm(
        model_a=str(tmp_path / "a.safetensors"),
        model_b=str(tmp_path / "b.safetensors"),
        out=str(tmp_path / "out.safetensors"),
        source=WeightsSource.MANUAL,
        weights_text="global=0.5",
    )
    return replace(form, **changes)


def parse_with_the_real_parser(args: tuple[str, ...]) -> object:
    parser, _, _, operations = cli.build_parsers()
    namespace = parser.parse_args(["--events", *args])
    check_merge_args(namespace, operations["merge"])
    return namespace


def test_the_precision_names_are_the_ones_of_the_command_line() -> None:
    assert PRECISIONS == CLI_PRECISIONS
    assert KEEP_PRECISION == CLI_KEEP


def test_the_command_is_a_known_one() -> None:
    assert merge_args(base(Path("/x")))[0] in KNOWN_COMMANDS


def test_the_plain_merge_is_the_options_then_the_models_after_two_dashes(tmp_path: Path) -> None:
    args = merge_args(base(tmp_path))

    assert args == (
        "merge",
        "--method=weighted_sum",
        f"--out={tmp_path / 'out.safetensors'}",
        "--weights=global=0.5",
        "--",
        str(tmp_path / "a.safetensors"),
        str(tmp_path / "b.safetensors"),
    )


def test_the_check_adds_only_the_check_flag(tmp_path: Path) -> None:
    form = base(tmp_path)

    assert merge_args(form, check=True) == (
        *merge_args(form)[:-3],
        "--check",
        *merge_args(form)[-3:],
    )


def test_the_paths_are_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    form = base(tmp_path, model_a="a.safetensors", model_b="b.safetensors", out="o.safetensors")

    args = merge_args(form)

    assert f"--out={tmp_path / 'o.safetensors'}" in args
    assert args[-2:] == (str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors"))


def test_a_path_that_starts_with_a_dash_is_a_model_not_an_option(tmp_path: Path) -> None:
    form = base(tmp_path, model_a="-a.safetensors", out="--out.safetensors")

    args = merge_args(form)

    assert args[-2].endswith("/-a.safetensors") and args[-2].startswith("/")
    assert args.index("--") < args.index(args[-2])
    assert any(arg.startswith("--out=/") for arg in args)
    parse_with_the_real_parser(args)


def test_spaces_and_quotes_in_a_name_stay_one_argument(tmp_path: Path) -> None:
    form = base(tmp_path, model_a=str(tmp_path / "my 'model'.safetensors"))

    assert str(tmp_path / "my 'model'.safetensors") in merge_args(form)


def test_models_are_trimmed_and_empty_slots_are_left_out(tmp_path: Path) -> None:
    form = base(tmp_path, model_a=f"  {tmp_path / 'a.safetensors'}  ", model_c="   ")

    args = merge_args(form)

    assert args[-2:] == (str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors"))
    assert form.models() == (str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors"))


def test_options_that_keep_the_default_are_not_written(tmp_path: Path) -> None:
    args = merge_args(base(tmp_path))

    assert not any(
        arg.startswith(("--precision", "--new-blocks", "--keep-prefix", "--no-hash"))
        for arg in args
    )


def test_the_other_options_are_written_when_chosen(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        precision="bf16",
        keep_prefix=True,
        new_blocks="from_source",
        no_hash=True,
    )

    args = merge_args(form)

    assert {"--precision=bf16", "--keep-prefix", "--new-blocks=from_source", "--no-hash"} <= set(
        args
    )
    parse_with_the_real_parser(args)


def test_a_preset_is_given_with_its_bounds(tmp_path: Path) -> None:
    form = base(tmp_path, source=WeightsSource.PRESET, preset="ramp_up", low="0.1", high="0.9")

    args = merge_args(form)

    assert "--preset=ramp_up" in args and "--low=0.1" in args and "--high=0.9" in args
    assert not any(arg.startswith("--weights") for arg in args)


def test_a_preset_that_is_the_same_everywhere_leaves_out_the_lower_value(tmp_path: Path) -> None:
    form = base(tmp_path, source=WeightsSource.PRESET, preset="flat", low="0.1", high="0.5")

    args = merge_args(form)

    assert "--high=0.5" in args and not any(arg.startswith("--low") for arg in args)
    parse_with_the_real_parser(args)


def test_a_random_seed_is_given_with_its_bounds(tmp_path: Path) -> None:
    form = base(tmp_path, source=WeightsSource.RANDOM, seed=" 042 ", low="0.2", high="0.7")

    args = merge_args(form)

    assert "--random-seed=42" in args and "--low=0.2" in args and "--high=0.7" in args


def test_the_bounds_are_dropped_when_the_weights_are_typed(tmp_path: Path) -> None:
    form = base(tmp_path, low="0.1", high="0.9", preset="ramp_up", seed="3")

    args = merge_args(form)

    assert not any(arg.startswith(("--low", "--high", "--preset", "--random-seed")) for arg in args)


def test_a_source_with_nothing_chosen_gives_no_weights_option(tmp_path: Path) -> None:
    for source in WeightsSource:
        form = base(tmp_path, source=source, weights_text="", preset="", seed="", high="0.5")

        args = merge_args(form)

        assert not any(
            arg.startswith(("--weights", "--preset", "--random-seed", "--low", "--high"))
            for arg in args
        )


def test_the_job_has_a_label_with_the_output_name(tmp_path: Path) -> None:
    form = base(tmp_path)

    assert merge_job(form).label == "Merge into out.safetensors"
    assert merge_job(form, check=True).label == "Check the merge into out.safetensors"
    assert merge_job(form).args == merge_args(form)


@pytest.mark.parametrize(
    "form",
    [
        MergeForm(out="/x/o.safetensors"),
        MergeForm(model_a="/x/a.safetensors", out=""),
        MergeForm(model_a="/x/a.safetensors", out="   "),
    ],
)
def test_a_form_without_models_or_without_an_output_cannot_make_a_command(
    form: MergeForm,
) -> None:
    with pytest.raises(InvalidMergeForm):
        merge_args(form)


@pytest.mark.parametrize(
    "text", ["abc", "1.5", "-3", "1e3", str(MAX_RANDOM_SEED + 1), "0x10", "9" * 5000]
)
def test_a_seed_that_is_not_a_whole_number_in_range_is_refused_with_what_to_do(text: str) -> None:
    with pytest.raises(InvalidMergeForm, match="whole number"):
        parse_seed(text)


def test_a_seed_is_read_as_a_number_or_nothing() -> None:
    assert parse_seed("") is None and parse_seed("  ") is None
    assert parse_seed("0") == 0
    assert parse_seed(str(MAX_RANDOM_SEED)) == MAX_RANDOM_SEED
    assert parse_seed("0" * 30 + "42") == 42


@pytest.mark.parametrize("text", ["abc", "0,5", "nan", "inf", "-inf"])
def test_a_bound_that_is_not_a_number_is_refused_with_what_to_do(text: str) -> None:
    with pytest.raises(InvalidMergeForm, match="point"):
        parse_bound(text, "low")


def test_the_errors_name_their_field() -> None:
    with pytest.raises(InvalidMergeForm) as seed:
        parse_seed("x")
    with pytest.raises(InvalidMergeForm) as bound:
        parse_bound("x", "high")

    assert (seed.value.field, bound.value.field) == ("seed", "high")
    assert str(bound.value).startswith("The upper value must")


def test_a_bound_is_read_as_a_number_or_nothing() -> None:
    assert parse_bound("", "low") is None
    assert parse_bound(" 0.25 ", "low") == 0.25
    assert parse_bound("-1", "low") == -1.0


def test_the_form_parse_errors_reach_the_command(tmp_path: Path) -> None:
    with pytest.raises(InvalidMergeForm):
        merge_args(base(tmp_path, source=WeightsSource.RANDOM, seed="x"))
    with pytest.raises(InvalidMergeForm):
        merge_args(base(tmp_path, source=WeightsSource.PRESET, preset="ramp_up", high="x"))
    with pytest.raises(InvalidMergeForm):
        merge_args(base(tmp_path, source=WeightsSource.PRESET, preset="ramp_up", low="x"))


def models_for(method: str, tmp_path: Path) -> dict[str, Any]:
    count = METHODS[method].min_inputs
    names = ("model_a", "model_b", "model_c")
    return {
        name: str(tmp_path / f"{name}.safetensors") if index < count else ""
        for index, name in enumerate(names)
    }


WEIGHT_MODES: list[dict[str, Any]] = [
    {"source": WeightsSource.MANUAL, "weights_text": "global=0.5"},
    {"source": WeightsSource.MANUAL, "weights_text": "global=0.3, blocks.0-5=0.8"},
    *(
        {"source": WeightsSource.PRESET, "preset": name, "low": "0.1", "high": "0.8"}
        for name in PRESETS
    ),
    *({"source": WeightsSource.PRESET, "preset": name, "high": "0.6"} for name in PRESETS),
    {"source": WeightsSource.PRESET, "preset": "ramp_up"},
    {"source": WeightsSource.RANDOM, "seed": "7"},
    {"source": WeightsSource.RANDOM, "seed": "7", "low": "0.2", "high": "0.9"},
]


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("weights", WEIGHT_MODES, ids=lambda w: str(w)[:60])
@pytest.mark.parametrize("method", list(METHODS))
def test_the_real_parser_takes_every_method_with_every_weight_mode(
    tmp_path: Path, method: str, weights: dict[str, Any], check: bool
) -> None:
    form = replace(base(tmp_path), method=method, **models_for(method, tmp_path))
    form = replace(form, **weights)

    namespace = parse_with_the_real_parser(merge_args(form, check=check))

    assert namespace.method == method  # type: ignore[attr-defined]
    assert namespace.check is check  # type: ignore[attr-defined]
    assert [str(p) for p in namespace.models] == list(form.models())  # type: ignore[attr-defined]


@pytest.mark.parametrize("method", [m for m, i in METHODS.items() if not i.needs_weights])
def test_the_automatic_methods_are_taken_without_weights(tmp_path: Path, method: str) -> None:
    form = replace(
        base(tmp_path, source=WeightsSource.PRESET, weights_text="", preset=""),
        method=method,
        **models_for(method, tmp_path),
    )

    parse_with_the_real_parser(merge_args(form))


@pytest.mark.parametrize("precision", [KEEP_PRECISION, *PRECISIONS])
@pytest.mark.parametrize("new_blocks", ["keep_a", "from_source"])
@pytest.mark.parametrize("flags", [(False, False), (True, True)])
def test_the_real_parser_takes_every_other_option(
    tmp_path: Path, precision: str, new_blocks: str, flags: tuple[bool, bool]
) -> None:
    form = base(
        tmp_path,
        precision=precision,
        new_blocks=new_blocks,
        keep_prefix=flags[0],
        no_hash=flags[1],
    )

    namespace = parse_with_the_real_parser(merge_args(form))

    assert namespace.precision == precision  # type: ignore[attr-defined]
    assert namespace.new_blocks == new_blocks  # type: ignore[attr-defined]
    assert namespace.keep_prefix is flags[0] and namespace.no_hash is flags[1]  # type: ignore[attr-defined]


def test_three_models_with_model_stock_are_taken(tmp_path: Path) -> None:
    form = base(
        tmp_path,
        method="model_stock",
        model_c=str(tmp_path / "c.safetensors"),
        source=WeightsSource.PRESET,
        preset="",
    )

    namespace = parse_with_the_real_parser(merge_args(form))

    assert len(namespace.models) == 3  # type: ignore[attr-defined]


def test_a_bad_bound_is_not_read_while_no_weights_are_chosen(tmp_path: Path) -> None:
    form = base(tmp_path, source=WeightsSource.PRESET, preset="", high="oops")

    assert weights_choice(form) is None
    assert weights_choice(replace(form, source=WeightsSource.RANDOM, seed="")) is None


def test_the_choice_builds_the_weights_for_a_layout() -> None:
    profile = build_profile(GENERATIONS[28])

    manual = WeightsChoice(weights="global=0.25").build(profile)
    preset = WeightsChoice(preset="flat", high=0.5).build(profile)
    random = WeightsChoice(random_seed=3, low=0.2, high=0.4).build(profile)

    assert manual.group_weight("blocks.0") == 0.25
    assert preset.group_weight("blocks.5") == 0.5
    assert 0.2 <= random.group_weight("blocks.5") <= 0.4


def test_the_real_parser_reads_back_the_values_of_the_form(tmp_path: Path) -> None:
    preset = base(
        tmp_path, source=WeightsSource.PRESET, preset="ramp_up", low="0.1", high="0.00001"
    )
    manual = base(tmp_path, weights_text="global=0.25, blocks.0-5=0.8")
    random = base(tmp_path, source=WeightsSource.RANDOM, seed="42", low="1e-5", high="0.9")

    by_preset = parse_with_the_real_parser(merge_args(preset))
    by_text = parse_with_the_real_parser(merge_args(manual))
    by_seed = parse_with_the_real_parser(merge_args(random))

    assert (by_preset.preset, by_preset.low, by_preset.high) == ("ramp_up", 0.1, 1e-05)  # type: ignore[attr-defined]
    assert by_preset.weights is None and by_preset.random_seed is None  # type: ignore[attr-defined]
    assert by_text.weights == "global=0.25, blocks.0-5=0.8"  # type: ignore[attr-defined]
    assert by_text.preset is None and by_text.low is None and by_text.high is None  # type: ignore[attr-defined]
    assert (by_seed.random_seed, by_seed.low, by_seed.high) == (42, 1e-05, 0.9)  # type: ignore[attr-defined]
    assert by_seed.weights is None and by_seed.preset is None  # type: ignore[attr-defined]


def test_the_target_is_the_absolute_output_of_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    form = base(tmp_path, out="  sub/result.safetensors ")

    target = merge_target(form)
    args = merge_args(form)
    monkeypatch.chdir("/")  # a later change of the working folder does not move it

    assert target == tmp_path / "sub" / "result.safetensors"
    assert f"--out={target}" in args
    assert merge_target(replace(form, out="  ")) is None
