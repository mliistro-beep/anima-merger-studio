"""What the Merge page says before it runs: plain messages with what to do."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.merge_validation import FormProblem, validate_form


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    made = {}
    for name in ("a", "b", "c"):
        path = tmp_path / f"{name}.safetensors"
        path.write_bytes(b"x")
        made[name] = path
    return made


@pytest.fixture
def good(files: dict[str, Path], tmp_path: Path) -> MergeForm:
    return MergeForm(
        model_a=str(files["a"]),
        model_b=str(files["b"]),
        out=str(tmp_path / "out.safetensors"),
        source=WeightsSource.MANUAL,
        weights_text="global=0.5",
    )


COUNTS = (28, 28, None)


def fields(problems: tuple[FormProblem, ...]) -> list[str]:
    return [problem.field for problem in problems]


def text_of(problems: tuple[FormProblem, ...], field: str) -> str:
    return next(problem.text for problem in problems if problem.field == field)


def test_a_good_form_has_no_problem(good: MergeForm) -> None:
    assert validate_form(good, COUNTS) == ()


def test_the_block_counts_may_be_missing_for_a_slot_that_is_empty(good: MergeForm) -> None:
    assert validate_form(good, (28, 28)) == ()


def test_an_empty_form_asks_for_the_models_and_the_output() -> None:
    problems = validate_form(MergeForm(), (None, None, None))

    assert fields(problems) == ["model_a", "model_b", "out", "weights"]
    assert "Choose model A" in text_of(problems, "model_a")
    assert "Choose model B" in text_of(problems, "model_b")
    assert "Choose where" in text_of(problems, "out")


def test_a_method_that_needs_three_models_asks_for_the_third(good: MergeForm) -> None:
    problems = validate_form(replace(good, method="add_difference"), COUNTS)

    assert fields(problems) == ["model_c"]
    assert "Choose model C" in text_of(problems, "model_c")
    assert "3 models" in text_of(problems, "model_c")


def test_the_roles_are_named_in_the_message(good: MergeForm) -> None:
    problems = validate_form(replace(good, method="model_stock"), COUNTS)

    assert "C (other)" in text_of(problems, "model_c")


def test_a_third_model_for_a_two_model_method_is_refused_with_what_to_do(
    good: MergeForm, files: dict[str, Path]
) -> None:
    form = replace(good, model_c=str(files["c"]))

    problems = validate_form(form, (28, 28, 28))

    assert fields(problems) == ["model_c"]
    assert "Clear model C" in text_of(problems, "model_c")


def test_a_file_that_is_not_safetensors_is_refused(good: MergeForm, tmp_path: Path) -> None:
    bad = tmp_path / "x.ckpt"
    bad.write_bytes(b"x")

    problems = validate_form(replace(good, model_b=str(bad)), COUNTS)

    assert fields(problems) == ["model_b"]
    assert ".ckpt" in text_of(problems, "model_b")


def test_a_file_that_is_missing_is_refused(good: MergeForm, tmp_path: Path) -> None:
    problems = validate_form(replace(good, model_a=str(tmp_path / "gone.safetensors")), COUNTS)

    assert "does not exist" in text_of(problems, "model_a")


def test_a_file_not_read_yet_or_not_usable_says_where_to_look(good: MergeForm) -> None:
    problems = validate_form(good, (28, None, None))

    assert fields(problems) == ["model_b"]
    assert "message under" in text_of(problems, "model_b")


def test_a_smaller_model_first_is_refused_and_explained(good: MergeForm) -> None:
    problems = validate_form(good, (28, 40, None))

    assert fields(problems) == ["models"]
    text = text_of(problems, "models")
    assert "model A has 28 blocks" in text and "model B has 40" in text
    assert "largest" in text and "first" in text


def test_the_largest_model_is_named_among_three(good: MergeForm, files: dict[str, Path]) -> None:
    form = replace(good, method="add_difference", model_c=str(files["c"]))

    problems = validate_form(form, (28, 28, 52))

    assert "model C has 52" in text_of(problems, "models")


def test_a_larger_first_model_is_fine(good: MergeForm) -> None:
    assert validate_form(good, (40, 28, None)) == ()


def test_the_output_must_be_given_and_end_in_safetensors(good: MergeForm, tmp_path: Path) -> None:
    problems = validate_form(replace(good, out=str(tmp_path / "out.bin")), COUNTS)

    assert fields(problems) == ["out"]
    assert ".safetensors" in text_of(problems, "out")


def test_an_existing_output_is_refused_before_running(good: MergeForm, tmp_path: Path) -> None:
    (tmp_path / "out.safetensors").write_bytes(b"x")

    problems = validate_form(good, COUNTS)

    assert fields(problems) == ["out"]
    assert "already exists" in text_of(problems, "out")
    assert "never overwritten" in text_of(problems, "out")


def test_the_output_may_not_be_a_source(good: MergeForm) -> None:
    problems = validate_form(replace(good, out=good.model_a), COUNTS)

    assert fields(problems) == ["out"]
    assert "input" in text_of(problems, "out") or "source" in text_of(problems, "out")


def test_the_output_folder_must_exist(good: MergeForm, tmp_path: Path) -> None:
    problems = validate_form(replace(good, out=str(tmp_path / "no" / "o.safetensors")), COUNTS)

    assert "folder does not exist" in text_of(problems, "out")


def test_a_blend_needs_weights_and_says_how_to_give_them(good: MergeForm) -> None:
    for form in (
        replace(good, weights_text=""),
        replace(good, source=WeightsSource.PRESET, preset=""),
    ):
        problems = validate_form(form, COUNTS)

        assert fields(problems) == ["weights"]
        assert "needs weights" in text_of(problems, "weights")


@pytest.mark.parametrize("method", ["model_stock", "cosine_a", "cosine_b"])
def test_an_automatic_method_needs_no_weights(good: MergeForm, method: str) -> None:
    form = replace(good, method=method, weights_text="", model_c="x")
    counts = (28, 28, 28)

    problems = validate_form(form, counts)

    assert "weights" not in fields(problems)


def test_weights_text_that_does_not_parse_gives_the_message_of_the_core(good: MergeForm) -> None:
    problems = validate_form(replace(good, weights_text="global=abc"), COUNTS)

    assert fields(problems) == ["weights"]
    assert "abc" in text_of(problems, "weights")
    assert text_of(problems, "weights")[0].isupper()


def test_weights_text_is_read_for_the_block_count_of_a(good: MergeForm) -> None:
    form = replace(good, weights_text="blocks.30=0.5")

    assert fields(validate_form(form, COUNTS)) == ["weights"]
    assert validate_form(form, (40, 28, None)) == ()


def test_weights_text_is_not_read_while_a_is_unknown(good: MergeForm) -> None:
    problems = validate_form(replace(good, weights_text="blocks.30=0.5"), (None, 28, None))

    assert "weights" not in fields(problems)


def test_an_unknown_preset_is_refused(good: MergeForm) -> None:
    form = replace(good, source=WeightsSource.PRESET, preset="nope")

    assert "not a preset" in text_of(validate_form(form, COUNTS), "preset")


def test_a_preset_with_its_bounds_is_fine(good: MergeForm) -> None:
    form = replace(good, source=WeightsSource.PRESET, preset="ramp_up", low="0.2", high="0.8")

    assert validate_form(form, COUNTS) == ()


def test_the_lower_value_may_not_be_above_the_upper(good: MergeForm) -> None:
    form = replace(good, source=WeightsSource.PRESET, preset="ramp_up", low="0.9", high="0.1")

    problems = validate_form(form, COUNTS)

    assert fields(problems) == ["weights"]
    assert "above" in text_of(problems, "weights")


def test_a_bound_that_is_not_a_number_names_its_field(good: MergeForm) -> None:
    low = replace(good, source=WeightsSource.PRESET, preset="ramp_up", low="a")
    high = replace(low, low="", high="0,5")

    assert fields(validate_form(low, COUNTS)) == ["low"]
    assert fields(validate_form(high, COUNTS)) == ["high"]


def test_a_bound_is_checked_even_before_a_is_known(good: MergeForm) -> None:
    form = replace(good, source=WeightsSource.PRESET, preset="ramp_up", low="a")

    assert fields(validate_form(form, (None, 28, None))) == ["model_a", "low"]


def test_a_random_seed_is_needed_and_checked(good: MergeForm) -> None:
    random = replace(good, source=WeightsSource.RANDOM)

    assert "Type a seed" in text_of(validate_form(random, COUNTS), "seed")
    assert "Type a seed" in text_of(validate_form(replace(random, method="slerp"), COUNTS), "seed")
    assert "whole number" in text_of(validate_form(replace(random, seed="1.5"), COUNTS), "seed")
    assert validate_form(replace(random, seed=str(MAX_RANDOM_SEED)), COUNTS) == ()
    assert validate_form(replace(random, seed="0", low="0.1", high="0.2"), COUNTS) == ()


def test_the_seed_problem_is_one_message_even_with_a_bound_problem(good: MergeForm) -> None:
    form = replace(good, source=WeightsSource.RANDOM, seed="x", low="y")

    assert fields(validate_form(form, COUNTS)) == ["seed", "low"]


def test_an_unknown_method_is_refused(good: MergeForm) -> None:
    problems = validate_form(replace(good, method="average"), COUNTS)

    assert fields(problems) == ["method"]
    assert "Choose one of" in text_of(problems, "method")


def test_an_unknown_precision_or_new_blocks_mode_is_refused(good: MergeForm) -> None:
    problems = validate_form(replace(good, precision="int4", new_blocks="mix"), COUNTS)

    assert fields(problems) == ["precision", "new_blocks"]


@pytest.mark.parametrize("method", ["model_stock", "cosine_a", "cosine_b"])
def test_an_empty_seed_is_no_problem_for_a_method_that_needs_no_weights(
    good: MergeForm, method: str
) -> None:
    form = replace(good, method=method, source=WeightsSource.RANDOM, seed="", model_c="")
    counts = (28, 28, 28)
    form = replace(form, model_c=good.model_a) if method == "model_stock" else form

    assert validate_form(form, counts) == ()


def test_a_bad_seed_is_still_told_for_a_method_that_needs_no_weights(good: MergeForm) -> None:
    form = replace(good, method="cosine_a", source=WeightsSource.RANDOM, seed="x")

    assert "whole number" in text_of(validate_form(form, COUNTS), "seed")


def test_the_lower_value_is_not_read_for_a_preset_that_ignores_it(good: MergeForm) -> None:
    flat = replace(good, source=WeightsSource.PRESET, preset="flat", low="oops", high="0.5")
    ramp = replace(flat, preset="ramp_up")

    assert validate_form(flat, COUNTS) == ()
    assert fields(validate_form(ramp, COUNTS)) == ["low"]
