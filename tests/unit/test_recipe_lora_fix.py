"""The recipe of a conflict fix: schema 5, written, read back, validated, refused when tampered."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import __version__
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_fix_thresholds import MAX_FIX_RANK
from anima_merger.core.io import read_header
from anima_merger.core.recipe import (
    MAX_KNOWN_VERSION,
    MAX_RECIPE_CHARS,
    RECIPE_KEY,
    InvalidRecipe,
    parse_any_recipe,
    parse_recipe,
    read_any_recipe,
)
from anima_merger.core.recipe_lora_fix import (
    LORA_FIX_SCHEMA_VERSION,
    LoraFixRecipe,
    build_lora_fix_recipe,
    parse_lora_fix_recipe,
    read_lora_fix_recipe,
)
from anima_merger.core.weights import BlockWeights
from tests.st_files import write_safetensors

SHA_A, SHA_B = "ab" * 32, "cd" * 32


def lora_entry(
    name: str, sha: str | None, *, blocks: int = 28, source: int = 28, strength: float = 1.0
) -> dict[str, Any]:
    weights = BlockWeights(build_profile(GENERATIONS[blocks])).to_dict()
    return {
        "file_name": name,
        "sha256": sha,
        "strength": strength,
        "weights": weights,
        "source_blocks": source,
        "mapped_blocks": blocks,
        "source_assumed": False,
    }


def fix_data(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": LORA_FIX_SCHEMA_VERSION,
        "operation": "lora_fix",
        "app_version": __version__,
        "reference": lora_entry("style.safetensors", SHA_A),
        "fix": lora_entry("subject.safetensors", None),
        "target_blocks": 28,
        "method": "projection",
        "amount": 1.0,
        "directions": "all",
        "side": "output",
        "blocks": None,
        "metadata": "first",
        "precision": "keep",
    }
    data.update(changes)
    return data


def test_the_schema_version_is_5() -> None:
    assert LORA_FIX_SCHEMA_VERSION == 5


def test_a_valid_recipe_round_trips_through_its_canonical_text() -> None:
    recipe = build_lora_fix_recipe(**fix_data(amount=0.33, directions=4, blocks=[3, 1]))
    text = recipe.to_json()
    again = parse_lora_fix_recipe(text)
    assert again == recipe and again.to_json() == text
    data = json.loads(text)
    assert data["operation"] == "lora_fix" and data["method"] == "projection"
    assert data["amount"] == 0.33 and data["directions"] == 4 and data["blocks"] == [1, 3]
    assert data["reference"]["file_name"] == "style.safetensors"
    assert text == json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def test_all_directions_and_every_block_are_written_as_all_and_null() -> None:
    data = json.loads(build_lora_fix_recipe(**fix_data()).to_json())
    assert data["directions"] == "all" and data["blocks"] is None


def test_the_labels_name_the_reference_and_the_fixed_lora() -> None:
    recipe = build_lora_fix_recipe(**fix_data())
    assert recipe.source_labels() == (
        ("reference", "style.safetensors"),
        ("fixed", "subject.safetensors"),
    )
    assert recipe.method_name == "lora fix (projection)"


def test_hashes_are_added_for_the_reference_and_then_the_fixed_lora() -> None:
    recipe = build_lora_fix_recipe(**fix_data()).with_hashes([SHA_A, SHA_B])
    assert recipe.reference.sha256 == SHA_A and recipe.fix.sha256 == SHA_B
    assert recipe.with_hashes([None, None]).fix.sha256 is None


@pytest.mark.parametrize(
    "hashes", [[SHA_A], [SHA_A, SHA_B, SHA_A], [SHA_A, "xyz"], [SHA_A.upper(), None]]
)
def test_wrong_hashes_are_refused(hashes: list[str | None]) -> None:
    with pytest.raises(InvalidRecipe):
        build_lora_fix_recipe(**fix_data()).with_hashes(hashes)


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"schema_version": 3}, "schema_version"),
        ({"operation": "lora_merge"}, "operation"),
        ({"method": "gram"}, "method"),
        ({"amount": 1.5}, "amount"),
        ({"amount": -0.1}, "amount"),
        ({"amount": True}, "amount"),
        ({"amount": float("nan")}, "amount"),
        ({"directions": 0}, "directions"),
        ({"directions": "some"}, "directions"),
        ({"directions": True}, "directions"),
        ({"directions": MAX_FIX_RANK + 1}, "directions"),
        ({"side": "both"}, "side"),
        ({"side": True}, "side"),
        ({"side": None}, "side"),
        ({"blocks": []}, "blocks"),
        ({"blocks": [28]}, "blocks"),
        ({"blocks": [-1]}, "blocks"),
        ({"blocks": [1, 1]}, "blocks"),
        ({"blocks": [True]}, "blocks"),
        ({"target_blocks": 30}, "target_blocks"),
        ({"metadata": "everything"}, "metadata"),
        ({"precision": "fp8"}, "precision"),
        ({"app_version": ""}, "app_version"),
        ({"extra": 1}, "extra"),
        ({"reference": lora_entry("a.safetensors", "nothex")}, "sha256"),
        ({"fix": lora_entry("b.safetensors", None, blocks=40)}, "does not remap"),
        ({"reference": lora_entry("a.safetensors", None, strength=0.5)}, "strength"),
        ({"fix": lora_entry("b.safetensors", None, strength=2)}, "strength"),
        ({"reference": lora_entry("a.safetensors", SHA_A), "fix": lora_entry("b", SHA_A)}, "same"),
    ],
)
def test_a_tampered_recipe_is_refused(changes: dict[str, Any], text: str) -> None:
    with pytest.raises(InvalidRecipe, match=text):
        build_lora_fix_recipe(**fix_data(**changes))
    with pytest.raises(InvalidRecipe, match=text):
        parse_lora_fix_recipe(json.dumps(fix_data(**changes)))


HUGE = 10**400  # an integer no float can hold: math.isfinite raises OverflowError for it


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "where",
    ["amount", "reference strength", "fix strength"],
)
def test_a_huge_integer_is_an_invalid_recipe_and_never_an_overflow_error(
    where: str, sign: int
) -> None:
    options: dict[str, dict[str, Any]] = {
        "amount": {"amount": sign * HUGE},
        "reference strength": {
            "reference": lora_entry("a.safetensors", None, strength=sign * HUGE)
        },
        "fix strength": {"fix": lora_entry("b.safetensors", None, strength=sign * HUGE)},
    }
    changes = options[where]
    text = json.dumps(fix_data(**changes))
    for parse in (parse_lora_fix_recipe, parse_any_recipe):
        with pytest.raises(InvalidRecipe):
            parse(text)
    with pytest.raises(InvalidRecipe):
        build_lora_fix_recipe(**fix_data(**changes))


def test_the_turbo_check_reads_past_a_recipe_with_a_huge_integer() -> None:
    from anima_merger.core.safety_turbo import _recipe_sign

    text = json.dumps(fix_data(amount=HUGE))
    assert _recipe_sign(text) is None


def test_a_missing_field_is_refused() -> None:
    data = fix_data()
    del data["amount"]
    with pytest.raises(InvalidRecipe, match="amount"):
        parse_lora_fix_recipe(json.dumps(data))


@pytest.mark.parametrize("text", ["not json", "[1, 2]", "null", "{" * 100_000])
def test_text_that_is_not_a_recipe_object_is_refused(text: str) -> None:
    with pytest.raises(InvalidRecipe):
        parse_lora_fix_recipe(text)


def test_a_recipe_that_is_too_big_is_refused() -> None:
    with pytest.raises(InvalidRecipe, match="too big"):
        parse_lora_fix_recipe(" " * (MAX_RECIPE_CHARS + 1))


def test_the_recipe_is_read_back_from_the_metadata_of_a_file(tmp_path: Path) -> None:
    recipe = build_lora_fix_recipe(**fix_data(amount=0.5))
    path = write_safetensors(
        tmp_path / "out.safetensors", {"a": ("F32", (1,))}, {RECIPE_KEY: recipe.to_json()}
    )
    assert read_lora_fix_recipe(read_header(path)) == recipe


def test_a_file_without_a_recipe_reads_as_none(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "plain.safetensors", {"a": ("F32", (1,))}, None)
    assert read_lora_fix_recipe(read_header(path)) is None


def test_a_recipe_of_another_operation_is_refused_with_a_clear_text(tmp_path: Path) -> None:
    other = json.dumps({"schema_version": 3, "operation": "lora_merge"})
    path = write_safetensors(tmp_path / "m.safetensors", {"a": ("F32", (1,))}, {RECIPE_KEY: other})
    with pytest.raises(InvalidRecipe, match="not the recipe of a conflict fix"):
        read_lora_fix_recipe(read_header(path))


def test_the_generic_readers_know_the_schema_5_recipe(tmp_path: Path) -> None:
    recipe = build_lora_fix_recipe(**fix_data(side="input"))
    assert MAX_KNOWN_VERSION == LORA_FIX_SCHEMA_VERSION == 5
    assert parse_any_recipe(recipe.to_json()) == recipe
    path = write_safetensors(
        tmp_path / "out.safetensors", {"a": ("F32", (1,))}, {RECIPE_KEY: recipe.to_json()}
    )
    assert read_any_recipe(read_header(path)) == recipe


def test_a_merge_reader_refuses_the_fix_recipe_with_a_clear_text() -> None:
    text = build_lora_fix_recipe(**fix_data()).to_json()
    with pytest.raises(InvalidRecipe, match="recipe of a conflict fix"):
        parse_recipe(text)


def test_the_recipe_command_shows_the_fix_recipe() -> None:
    from anima_merger.cli_recipe_format import recipe_lines

    recipe = build_lora_fix_recipe(**fix_data(side="input", amount=0.5))
    text = "\n".join(recipe_lines(recipe, Path("out.safetensors")))
    assert "Method: lora fix (projection)" in text
    assert "Side: input; amount: 0.5; directions: all" in text
    assert "reference: style.safetensors" in text and "recipe schema 5" in text
    assert "fixed: subject.safetensors" in text


def test_the_model_is_frozen() -> None:
    recipe = build_lora_fix_recipe(**fix_data())
    assert isinstance(recipe, LoraFixRecipe)
    with pytest.raises(Exception, match="frozen"):
        recipe.amount = 0.5  # type: ignore[misc]


def test_the_metadata_of_the_recipe_is_its_one_key() -> None:
    recipe = build_lora_fix_recipe(**fix_data())
    assert recipe.to_metadata() == {RECIPE_KEY: recipe.to_json()}


def test_a_remapped_lora_is_refused_because_the_fix_does_not_remap() -> None:
    changes = {
        "target_blocks": 40,
        "reference": lora_entry("a.safetensors", None, blocks=40, source=40),
        "fix": lora_entry("b.safetensors", None, blocks=40, source=28),
    }
    with pytest.raises(InvalidRecipe, match="does not remap"):
        build_lora_fix_recipe(**fix_data(**changes))


def test_two_loras_of_the_larger_generation_are_valid() -> None:
    changes = {
        "target_blocks": 40,
        "reference": lora_entry("a.safetensors", None, blocks=40, source=40),
        "fix": lora_entry("b.safetensors", None, blocks=40, source=40),
    }
    assert build_lora_fix_recipe(**fix_data(**changes)).target_blocks == 40


def test_block_weights_that_are_not_neutral_are_refused() -> None:
    entry = lora_entry("a.safetensors", None)
    other = BlockWeights(build_profile(GENERATIONS[28])).to_dict()
    other["global"] = 0.5  # not the neutral weights the fix always uses
    with pytest.raises(InvalidRecipe, match="neutral"):
        build_lora_fix_recipe(**fix_data(reference={**entry, "weights": other}))


def test_the_side_and_the_largest_directions_are_in_the_text() -> None:
    recipe = build_lora_fix_recipe(**fix_data(side="input", directions=MAX_FIX_RANK))
    data = json.loads(recipe.to_json())
    assert data["side"] == "input" and data["directions"] == MAX_FIX_RANK
    assert parse_lora_fix_recipe(recipe.to_json()).side == "input"


def test_a_recipe_without_a_side_is_refused() -> None:
    data = fix_data()
    del data["side"]
    with pytest.raises(InvalidRecipe, match="side"):
        parse_lora_fix_recipe(json.dumps(data))
