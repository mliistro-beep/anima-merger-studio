"""The metadata of a checkpoint split in recipe, training keys and others."""

from pathlib import Path

from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_types import (
    MAX_META_ITEMS,
    MAX_META_KEY_CHARS,
    MAX_META_VALUE_CHARS,
    MetadataSplit,
)
from anima_merger.core.io import read_header
from anima_merger.core.recipe import RECIPE_KEY
from tests.unit.analyze_helpers import write_model
from tests.unit.merge_helpers import ckpt, merge


def split(tmp_path: Path, metadata: dict[str, str]) -> MetadataSplit:
    path = write_model(tmp_path / "m.safetensors", metadata=metadata)
    return analyze_checkpoint(read_header(path), read_weights=False).metadata


def test_training_keys_and_other_keys_are_told_apart_and_sorted(tmp_path: Path) -> None:
    result = split(tmp_path, {"ss_epoch": "3", "title": "x", "ss_lr": "1e-4", "author": "me"})
    assert [(i.key, i.value) for i in result.training] == [("ss_epoch", "3"), ("ss_lr", "1e-4")]
    assert [(i.key, i.value) for i in result.others] == [("author", "me"), ("title", "x")]
    assert (result.training_total, result.others_total) == (2, 2)
    assert result.recipe is None and result.recipe_problem is None


def test_metadata_of_other_programs_is_kept_as_it_is(tmp_path: Path) -> None:
    neo = {
        "merge_type": "weighted_sum",
        "merge_method": "slerp",
        "model_a": "a.safetensors",
        "block_weights": "[0.5, 0.5]",
        "base_alpha": "0.5",
    }
    result = split(tmp_path, neo)
    assert {i.key: i.value for i in result.others} == neo
    assert result.recipe is None and result.training == ()


def test_the_recipe_of_this_app_is_read_and_not_listed_as_plain_metadata(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    _, dest = merge(tmp_path, [a, b])
    result = analyze_checkpoint(read_header(dest), read_weights=False).metadata
    assert result.recipe is not None and result.recipe.method == "weighted_sum"
    assert [s.file_name for s in result.recipe.sources] == ["a.safetensors", "b.safetensors"]
    assert result.recipe_problem is None
    assert all(item.key != RECIPE_KEY for item in result.others)


def test_a_recipe_that_cannot_be_read_is_explained_not_ignored(tmp_path: Path) -> None:
    result = split(tmp_path, {RECIPE_KEY: "{not json", "title": "x"})
    assert result.recipe is None
    assert result.recipe_problem
    assert [i.key for i in result.others] == ["title"]


def test_text_from_the_file_is_escaped_and_shortened(tmp_path: Path) -> None:
    result = split(
        tmp_path,
        {"k‮" + "K" * 500: "v\x07" + "V" * 5000, "bell": "a\x1b[31mred"},
    )
    shown = {item.key: item.value for item in result.others}
    long_key = next(k for k in shown if k.startswith("k<U+202E>"))
    assert len(long_key) == MAX_META_KEY_CHARS and "..." in long_key
    assert len(shown[long_key]) == MAX_META_VALUE_CHARS
    assert shown["bell"] == "a<U+001B>[31mred"
    assert all("\x07" not in v and "\x1b" not in v for v in shown.values())


def test_a_file_with_thousands_of_keys_gives_a_bounded_list_and_exact_totals(
    tmp_path: Path,
) -> None:
    metadata = {f"key{n:05d}": "v" for n in range(2000)}
    metadata.update({f"ss_{n:05d}": "v" for n in range(300)})
    result = split(tmp_path, metadata)
    assert (result.others_total, result.training_total) == (2000, 300)
    assert len(result.others) == len(result.training) == MAX_META_ITEMS
    assert result.others[0].key == "key00000"
