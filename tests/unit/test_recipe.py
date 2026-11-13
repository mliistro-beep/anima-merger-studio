"""The recipe of a merge: canonical JSON in one metadata key, read back as untrusted input."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import __version__
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import read_header
from anima_merger.core.recipe import (
    MAX_RECIPE_CHARS,
    RECIPE_KEY,
    InvalidRecipe,
    Recipe,
    UnsupportedRecipeVersion,
    parse_recipe,
    read_recipe,
)
from anima_merger.core.weights import BlockCountMismatch
from tests.st_files import write_safetensors
from tests.unit.recipe_helpers import SHA, make_recipe, recipe_data, weights_28


def header_with(tmp_path: Path, metadata: dict[str, str] | None):  # type: ignore[no-untyped-def]
    path = write_safetensors(tmp_path / "x.safetensors", {"t": ("F32", (1,))}, metadata)
    return read_header(path)


def test_the_json_is_canonical_and_round_trips() -> None:
    recipe = make_recipe(seed=7)
    text = recipe.to_json()
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    assert parse_recipe(text) == recipe


def test_equal_recipes_built_in_another_order_give_the_same_text() -> None:
    data = recipe_data()
    shuffled = dict(reversed(list(data.items())))
    shuffled["weights"] = dict(reversed(list(data["weights"].items())))
    assert Recipe.model_validate(shuffled).to_json() == Recipe.model_validate(data).to_json()


def test_the_recipe_holds_no_time_stamp_and_only_the_documented_fields() -> None:
    payload = json.loads(make_recipe().to_json())
    assert set(payload) == {
        "schema_version", "app_version", "method", "sources", "weights", "precision",
        "output_prefix", "new_blocks", "seed",
    }  # fmt: skip
    assert payload["app_version"] == __version__
    assert set(payload["sources"][0]) == {"role", "file_name", "sha256", "block_count", "prefix"}


def test_the_metadata_has_one_key_with_the_recipe_text() -> None:
    recipe = make_recipe()
    assert recipe.to_metadata() == {RECIPE_KEY: recipe.to_json()}
    assert RECIPE_KEY == "anima_merger.recipe"


def test_read_recipe_gives_none_without_the_key_and_the_recipe_with_it(tmp_path: Path) -> None:
    assert read_recipe(header_with(tmp_path, None)) is None
    assert read_recipe(header_with(tmp_path, {"other": "x"})) is None
    recipe = make_recipe()
    assert read_recipe(header_with(tmp_path, recipe.to_metadata())) == recipe


def test_the_weights_come_back_for_the_target_profile() -> None:
    recipe = make_recipe()
    assert recipe.block_weights(build_profile(GENERATIONS[28])) == weights_28()
    with pytest.raises(BlockCountMismatch):
        recipe.block_weights(build_profile(GENERATIONS[40]))


@pytest.mark.parametrize(
    "text",
    ["", "{", "not json", "[]", "null", "42", '"x"', "[" * 50_000, "\x00"],
)
def test_damaged_json_is_a_typed_error_that_says_what_to_do(text: str) -> None:
    with pytest.raises(InvalidRecipe, match="Open the model") as info:
        parse_recipe(text)
    assert "recipe" in str(info.value)


def test_a_text_over_the_cap_is_refused_before_it_is_parsed() -> None:
    with pytest.raises(InvalidRecipe, match="too big"):
        parse_recipe(" " * (MAX_RECIPE_CHARS + 1))


def test_a_future_schema_version_is_refused_clearly() -> None:
    data = recipe_data(schema_version=6, brand_new_field=True)
    with pytest.raises(UnsupportedRecipeVersion, match="newer version of Anima Merger Studio"):
        parse_recipe(json.dumps(data))


@pytest.mark.parametrize("version", [0, -1, "1", 1.5, True, None])
def test_a_schema_version_that_is_not_the_known_one_is_invalid(version: Any) -> None:
    with pytest.raises(InvalidRecipe, match="schema_version"):
        parse_recipe(json.dumps(recipe_data(schema_version=version)))


def test_a_missing_schema_version_is_invalid() -> None:
    data = recipe_data()
    del data["schema_version"]
    with pytest.raises(InvalidRecipe, match="schema_version"):
        parse_recipe(json.dumps(data))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("method", "nope"),
        ("method", 3),
        ("precision", "fp4"),
        ("output_prefix", "x."),
        ("new_blocks", "all"),
        ("seed", "7"),
        ("seed", 1.5),
        ("seed", True),
        ("seed", 2**64),
        ("app_version", ""),
        ("app_version", "v" * 100),
        ("app_version", "1.0\n2"),
        ("weights", []),
        ("weights", {"block_count": 40}),
        ("sources", []),
    ],
)
def test_a_wrong_value_is_invalid_and_the_message_names_the_field(field: str, value: Any) -> None:
    with pytest.raises(InvalidRecipe) as info:
        parse_recipe(json.dumps(recipe_data(**{field: value})))
    assert field in str(info.value)


def test_an_unknown_top_level_field_is_invalid() -> None:
    with pytest.raises(InvalidRecipe, match="brand_new_field"):
        parse_recipe(json.dumps(recipe_data(brand_new_field=1)))


def source(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(recipe_data()["sources"][0])
    base.update(changes)
    return base


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("file_name", ""),
        ("file_name", "dir/a.safetensors"),
        ("file_name", "dir\\a.safetensors"),
        ("file_name", ".."),
        ("file_name", "."),
        ("file_name", "x" * 256),
        ("file_name", "a\nb.safetensors"),
        ("file_name", "a‮b.safetensors"),
        ("sha256", "AB" * 32),
        ("sha256", "ab" * 31),
        ("sha256", "zz" * 32),
        ("block_count", 30),
        ("block_count", "28"),
        ("prefix", "other."),
        ("role", "B"),
    ],
)
def test_a_wrong_source_is_invalid(field: str, value: Any) -> None:
    sources = [source(**{field: value}), *recipe_data()["sources"][1:]]
    with pytest.raises(InvalidRecipe) as info:
        parse_recipe(json.dumps(recipe_data(sources=sources)))
    assert "sources" in str(info.value)


def test_a_file_name_with_accents_and_a_missing_hash_are_fine() -> None:
    sources = [source(file_name="città-é.safetensors", sha256=None)]
    sources.append(recipe_data()["sources"][1])
    recipe = parse_recipe(json.dumps(recipe_data(sources=sources)))
    assert recipe.sources[0].file_name == "città-é.safetensors"
    assert recipe.sources[0].sha256 is None


def test_the_roles_follow_the_alphabet_from_a() -> None:
    b = recipe_data()["sources"][1]
    with pytest.raises(InvalidRecipe, match="roles"):
        parse_recipe(json.dumps(recipe_data(sources=[source(), {**b, "role": "C"}])))


def test_the_number_of_sources_must_fit_the_method() -> None:
    sources = recipe_data()["sources"]
    with pytest.raises(InvalidRecipe, match="weighted_sum"):
        parse_recipe(json.dumps(recipe_data(sources=[*sources, {**sources[1], "role": "C"}])))
    with pytest.raises(InvalidRecipe, match="add_difference"):
        parse_recipe(json.dumps(recipe_data(method="add_difference")))
    stock = recipe_data(method="model_stock", sources=[*sources, {**sources[1], "role": "C"}])
    assert parse_recipe(json.dumps(stock)).method == "model_stock"
    with pytest.raises(InvalidRecipe, match="model_stock"):
        parse_recipe(json.dumps(recipe_data(method="model_stock")))


def test_too_many_sources_are_refused() -> None:
    many = [{**source(), "role": chr(ord("A") + i)} for i in range(27)]
    with pytest.raises(InvalidRecipe, match="sources"):
        parse_recipe(json.dumps(recipe_data(method="model_stock", sources=many)))


def test_the_weights_must_be_for_the_block_count_of_model_a() -> None:
    other = build_profile(GENERATIONS[40])
    from anima_merger.core.weights import BlockWeights

    with pytest.raises(InvalidRecipe, match="weights"):
        parse_recipe(json.dumps(recipe_data(weights=BlockWeights(other).to_dict())))


def test_a_damaged_recipe_in_a_file_raises_when_it_is_read(tmp_path: Path) -> None:
    header = header_with(tmp_path, {RECIPE_KEY: "{broken"})
    with pytest.raises(InvalidRecipe):
        read_recipe(header)


def test_the_message_does_not_echo_a_long_value() -> None:
    with pytest.raises(InvalidRecipe) as info:
        parse_recipe(json.dumps(recipe_data(method="Z" * 5000)))
    assert "ZZZZZZZZZZ" not in str(info.value)
    assert SHA not in str(info.value)


HOSTILE_KEYS = ["\x1b]0;evil\x07", "x‮y", "K" * 200_000, "line\nbreak", "\x00nul"]


@pytest.mark.parametrize("key", HOSTILE_KEYS, ids=["osc", "rlo", "huge", "newline", "nul"])
def test_a_hostile_field_name_is_neither_echoed_raw_nor_unbounded(key: str) -> None:
    data = recipe_data()
    top = {**data, key: 1}
    nested = recipe_data()
    nested["sources"][0][key] = 1
    for payload in (top, nested):
        with pytest.raises(InvalidRecipe) as info:
            parse_recipe(json.dumps(payload))
        text = str(info.value)
        assert text.isprintable()
        assert len(text) < 1500
        assert "\x1b" not in text and "‮" not in text


def test_many_problems_are_counted_and_the_message_stays_short() -> None:
    data = recipe_data()
    data.update({f"extra{i}": 1 for i in range(500)})
    with pytest.raises(InvalidRecipe, match="more") as info:
        parse_recipe(json.dumps(data))
    assert len(str(info.value)) < 1500


def test_weights_with_a_nan_or_an_infinity_are_invalid() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        weights = {**weights_28().to_dict(), "global": bad}
        with pytest.raises(InvalidRecipe, match="weights"):
            parse_recipe(json.dumps(recipe_data(weights=weights)))


def test_weights_nested_too_deep_are_invalid_and_never_recurse() -> None:
    deep: Any = 1
    for _ in range(60):
        deep = {"a": deep}
    weights = {**weights_28().to_dict(), "tensors": deep}
    with pytest.raises(InvalidRecipe, match="weights"):
        parse_recipe(json.dumps(recipe_data(weights=weights)))


@pytest.mark.parametrize("bad", [object(), {1, 2}, b"x", (1, float("nan"))])
def test_weights_that_are_not_plain_json_data_are_refused_when_built(bad: Any) -> None:
    from anima_merger.core.recipe import build_recipe

    weights = {**weights_28().to_dict(), "tensors": {"k": bad}}
    with pytest.raises(InvalidRecipe, match="weights"):
        build_recipe(**recipe_data(weights=weights))


def test_weights_with_too_many_entries_are_invalid() -> None:
    weights = {**weights_28().to_dict(), "tensors": {f"k{i}": 0 for i in range(20_001)}}
    with pytest.raises(InvalidRecipe, match="entries"):
        parse_recipe(json.dumps(recipe_data(weights=weights)))


def test_weights_with_names_that_are_not_text_are_refused_when_built() -> None:
    from anima_merger.core.recipe import build_recipe

    weights = {**weights_28().to_dict(), "tensors": {1: 0.5}}
    with pytest.raises(InvalidRecipe, match="names must be text"):
        build_recipe(**recipe_data(weights=weights))
