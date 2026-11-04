"""Turbo and the recipe of M1.8: the recipe key is not a sign of Turbo, its sources may be."""

from pathlib import Path

from anima_merger.core.recipe import MAX_RECIPE_CHARS, RECIPE_KEY
from anima_merger.core.safety import Code, Reliability, check_checkpoints
from anima_merger.core.safety_turbo import find_turbo
from tests.unit.recipe_helpers import make_recipe, recipe_data
from tests.unit.safety_helpers import checkpoint, codes
from tests.unit.weights_helpers import advice_smoke_check


def with_sources(*names: str) -> dict[str, str]:
    base = recipe_data()["sources"]
    sources = [{**base[0], "file_name": names[0]}, {**base[1], "file_name": names[1]}]
    return make_recipe(sources=sources).to_metadata()


def test_a_recipe_of_plain_sources_is_not_a_sign_of_turbo(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28, metadata=with_sources("a.safetensors", "b.safetensors"))
    assert find_turbo(model) is None
    assert check_checkpoints([model]).findings == ()


def test_a_turbo_source_in_the_recipe_gives_a_derived_message_not_this_is_turbo(
    tmp_path: Path,
) -> None:
    model = checkpoint(
        tmp_path, 28, metadata=with_sources("Anima-TURBO.safetensors", "b.safetensors")
    )
    sign = find_turbo(model)
    assert sign is not None and sign.source == "recipe"
    (found,) = check_checkpoints([model]).warnings
    assert found.code is Code.TURBO_DERIVED
    assert found.reliability is Reliability.PROBABLE
    assert "made from a Turbo source" in found.message
    assert "'Anima-TURBO.safetensors'" in found.message
    assert "looks like a Turbo model" not in found.message
    assert "CFG 1" in found.message
    assert advice_smoke_check(found.message)


def test_a_turbo_source_in_any_role_is_found(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28, metadata=with_sources("a.safetensors", "turbo_b.safetensors"))
    (found,) = check_checkpoints([model]).warnings
    assert found.code is Code.TURBO_DERIVED
    assert "'turbo_b.safetensors'" in found.message


def test_a_damaged_recipe_that_holds_the_word_gives_a_derived_message_that_says_so(
    tmp_path: Path,
) -> None:
    model = checkpoint(tmp_path, 28, metadata={RECIPE_KEY: '{"turbo": broken'})
    sign = find_turbo(model)
    assert sign is not None and sign.source == "recipe" and sign.unreadable
    (found,) = check_checkpoints([model]).warnings
    assert found.code is Code.TURBO_DERIVED
    assert "made from a Turbo source" in found.message
    assert "could not be read" in found.message
    assert "looks like a Turbo model" not in found.message
    assert advice_smoke_check(found.message)


def test_a_future_recipe_that_holds_the_word_is_treated_the_same_way(tmp_path: Path) -> None:
    text = '{"schema_version": 9, "sources": [{"file_name": "turbo.safetensors"}]}'
    model = checkpoint(tmp_path, 28, metadata={RECIPE_KEY: text})
    sign = find_turbo(model)
    assert sign is not None and sign.unreadable
    (found,) = check_checkpoints([model]).warnings
    assert found.code is Code.TURBO_DERIVED


def test_an_unreadable_recipe_without_the_word_is_ignored(tmp_path: Path) -> None:
    for text in ('{"broken', '{"schema_version": 9}', ""):
        model = checkpoint(tmp_path, 28, metadata={RECIPE_KEY: text}, name="x.safetensors")
        assert find_turbo(model) is None


def test_only_the_start_of_a_huge_unreadable_recipe_is_searched(tmp_path: Path) -> None:
    late = "x" * (MAX_RECIPE_CHARS + 10) + "turbo"
    model = checkpoint(tmp_path, 28, metadata={RECIPE_KEY: late})
    assert find_turbo(model) is None


def test_a_merge_of_a_merge_is_not_traced(tmp_path: Path) -> None:
    # The recipe names the file it was made from, not what that file was made from.
    middle = with_sources("middle.safetensors", "b.safetensors")
    model = checkpoint(tmp_path, 28, metadata=middle)
    assert find_turbo(model) is None


def test_other_metadata_is_still_scanned_beside_a_recipe(tmp_path: Path) -> None:
    metadata = {**with_sources("a.safetensors", "b.safetensors"), "description": "Turbo mix"}
    model = checkpoint(tmp_path, 28, metadata=metadata)
    sign = find_turbo(model)
    assert sign is not None and sign.source == "metadata" and sign.key == "description"
    assert [f.code for f in check_checkpoints([model]).findings] == [Code.TURBO]


def test_the_file_name_wins_over_the_recipe(tmp_path: Path) -> None:
    metadata = with_sources("turbo.safetensors", "b.safetensors")
    model = checkpoint(tmp_path, 28, name="my_turbo_mix.safetensors", metadata=metadata)
    sign = find_turbo(model)
    assert sign is not None and sign.source == "file name"


def test_a_derived_model_mixed_with_a_plain_one_is_a_mix(tmp_path: Path) -> None:
    derived = checkpoint(
        tmp_path, 28, name="d.safetensors", metadata=with_sources("turbo.safetensors", "b.s")
    )
    plain = checkpoint(tmp_path, 28, name="base.safetensors")
    report = check_checkpoints([derived, plain])
    assert codes(report.findings) == {Code.TURBO_DERIVED, Code.TURBO_MIXED}
