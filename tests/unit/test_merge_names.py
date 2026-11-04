"""A legitimate source is never refused for its name: the recipe records an escaped form."""

import os
from pathlib import Path

import pytest

from anima_merger.core import merge_ckpt
from anima_merger.core.io import read_header
from anima_merger.core.merge_ckpt import check_merge
from anima_merger.core.merge_errors import InvalidMergeRequest
from anima_merger.core.recipe import InvalidRecipe, build_recipe, read_recipe
from anima_merger.core.safety import Code
from tests.unit.merge_helpers import ckpt, merge, request_for
from tests.unit.recipe_helpers import recipe_data
from tests.unit.safety_helpers import codes

ODD_NAMES = [
    ("bidi‮.safetensors", "bidi<U+202E>.safetensors"),
    ("zwj‍.safetensors", "zwj<U+200D>.safetensors"),
    ("ctl\x01\nx.safetensors", "ctl<U+0001><U+000A>x.safetensors"),
    ("back\\slash.safetensors", "back<U+005C>slash.safetensors"),
    (os.fsdecode(b"bytes\xff\xfe.safetensors"), "bytes<0xFF><0xFE>.safetensors"),
]


@pytest.mark.parametrize(("name", "recorded"), ODD_NAMES)
def test_a_source_with_an_odd_name_merges_and_the_recipe_records_the_escaped_name(
    tmp_path: Path, name: str, recorded: str
) -> None:
    a = ckpt(tmp_path, name, seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    result, out = merge(tmp_path, [a, b])
    assert result.recipe.sources[0].file_name == recorded
    assert result.recipe.sources[1].file_name == "b.safetensors"
    assert read_recipe(read_header(out)) == result.recipe
    assert any("recorded in the recipe as" in w and recorded in w for w in result.warnings)


def test_a_name_that_is_too_long_once_escaped_is_cut_and_told(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "‮" * 80 + ".safetensors", seed=1)  # 240 bytes, 480 once escaped
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    result, _ = merge(tmp_path, [a, b], hash_sources=False)
    assert len(result.recipe.sources[0].file_name) == 255
    assert any("recorded in the recipe as" in w for w in result.warnings)


def test_a_plain_name_gives_no_such_warning(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    result, _ = merge(tmp_path, [a, b])
    assert not any("recorded in the recipe" in w for w in result.warnings)


def test_check_merge_reports_the_name_before_anything_is_hashed(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a‮.safetensors", seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    report = check_merge(request_for([a, b]))
    assert Code.RECORDED_NAME_DIFFERS in codes(report.warnings)
    assert not report.has_errors


def test_the_recipe_is_built_and_checked_before_the_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2)

    def refuse(*args: object, **kwargs: object) -> None:
        raise InvalidRecipe("the recipe cannot be built. Check the sources")

    def must_not_hash(*args: object, **kwargs: object) -> None:
        raise AssertionError("the sources were hashed")

    monkeypatch.setattr(merge_ckpt, "merge_recipe", refuse)
    monkeypatch.setattr(merge_ckpt, "hash_files", must_not_hash)
    with pytest.raises(InvalidRecipe):
        merge(tmp_path, [a, b])
    with pytest.raises(InvalidRecipe):
        check_merge(request_for([a, b]))


def test_more_models_than_the_recipe_can_name_are_a_typed_error_of_the_request(
    tmp_path: Path,
) -> None:
    a = ckpt(tmp_path, "a.safetensors")
    with pytest.raises(InvalidMergeRequest, match="26"):
        request_for([a] * 27, "model_stock")
    assert len(request_for([a] * 26, "model_stock").inputs) == 26


def test_building_a_recipe_never_leaks_a_pydantic_error() -> None:
    fields = recipe_data()
    fields["method"] = "nope"
    with pytest.raises(InvalidRecipe, match="method"):
        build_recipe(**fields)


def test_filling_in_the_hashes_is_checked_too() -> None:
    from tests.unit.recipe_helpers import make_recipe

    recipe = make_recipe()
    filled = recipe.with_hashes(("cd" * 32, "ef" * 32))
    assert [s.sha256 for s in filled.sources] == ["cd" * 32, "ef" * 32]
    assert filled.method == recipe.method and recipe.sources[0].sha256 == "ab" * 32
    with pytest.raises(InvalidRecipe, match="sha256"):
        recipe.with_hashes(("not a hash", None))
    with pytest.raises(InvalidRecipe, match="sources"):
        recipe.with_hashes(("cd" * 32,))
