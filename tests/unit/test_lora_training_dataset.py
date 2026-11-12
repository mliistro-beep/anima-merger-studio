"""The dataset part of the training settings: folders, image counts, resolution."""

import json

import pytest

from anima_merger.core.lora_training_dataset import (
    MAX_DATASETS_CHARS,
    MAX_DIRS_CHARS,
    MAX_FOLDERS,
    parse_dataset_dirs,
    read_dataset,
)

DIRS = json.dumps({"10_acl": {"n_repeats": 10, "img_count": 25}, "2_x": {"n_repeats": 2}})


def test_valid_folders_give_repeats_and_image_counts_with_the_raw_names() -> None:
    assert parse_dataset_dirs(DIRS) == {"10_acl": (10, 25), "2_x": (2, None)}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"a": 3}',
        '{"a": {"n_repeats": "10"}}',
        '{"a": {"n_repeats": -1}}',
        '{"a": {"img_count": 1.5}}',
        '{"a": {"img_count": true}}',
        '{"a": {"img_count": 1000000001}}',
        "{" * 50000,
        "x" * (MAX_DIRS_CHARS + 1),
    ],
)
def test_broken_or_impossible_folder_text_gives_none(text: str) -> None:
    assert parse_dataset_dirs(text) is None


def test_too_many_folders_give_none() -> None:
    many = json.dumps({f"{n}_f": {"n_repeats": 1} for n in range(MAX_FOLDERS + 1)})
    assert parse_dataset_dirs(many) is None
    ok = json.dumps({f"{n}_f": {"n_repeats": 1} for n in range(MAX_FOLDERS)})
    assert parse_dataset_dirs(ok) is not None


def test_no_metadata_gives_an_empty_dataset() -> None:
    info = read_dataset({})
    assert info.folders == () and info.folders_total == 0 and info.folders_readable is None
    assert info.settings == () and info.resolution is None


def test_folders_are_listed_with_escaped_names() -> None:
    text = json.dumps({"10_a‮b\x07": {"n_repeats": 10, "img_count": 5}})
    info = read_dataset({"ss_dataset_dirs": text})
    assert info.folders_readable is True and info.folders_total == 1
    folder = info.folders[0]
    assert folder.folder == "10_a<U+202E>b<U+0007>"
    assert (folder.repeats, folder.images) == (10, 5)


def test_a_broken_folder_text_is_reported_as_unreadable() -> None:
    info = read_dataset({"ss_dataset_dirs": "{oops"})
    assert info.folders_readable is False and info.folders == () and info.folders_total == 0


def test_the_image_counts_are_read_as_settings() -> None:
    info = read_dataset({"ss_num_train_images": "250", "ss_num_reg_images": "x"})
    assert [(s.key, s.value) for s in info.settings] == [
        ("ss_num_train_images", "250"),
        ("ss_num_reg_images", None),
    ]


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"modelspec.resolution": "1024x1024"}, "1024x1024"),
        ({"modelspec.resolution": "768x1344"}, "768x1344"),
        ({"ss_resolution": "(512, 640)"}, "512x640"),
        ({"ss_datasets": json.dumps([{"resolution": [896, 1152]}])}, "896x1152"),
        # modelspec wins over ss_resolution, which wins over ss_datasets
        (
            {
                "modelspec.resolution": "1024x1024",
                "ss_resolution": "(512, 512)",
                "ss_datasets": json.dumps([{"resolution": [64, 64]}]),
            },
            "1024x1024",
        ),
        ({"modelspec.resolution": "bad", "ss_resolution": "(512, 640)"}, "512x640"),
        ({"modelspec.resolution": "7x1024", "ss_resolution": "(99999, 1)"}, None),
        ({"modelspec.resolution": "1024x1024\n"}, None),
        ({"ss_datasets": "[1, 2"}, None),
        ({"ss_datasets": json.dumps([{"resolution": [1, 2, 3]}])}, None),
        ({"ss_datasets": json.dumps([{"resolution": ["a", "b"]}])}, None),
        ({"ss_datasets": json.dumps([])}, None),
        ({"ss_datasets": "[" * 100000}, None),
        ({"ss_datasets": "x" * (MAX_DATASETS_CHARS + 1)}, None),
    ],
)
def test_the_resolution_comes_from_the_first_source_that_parses(
    metadata: dict[str, str], expected: str | None
) -> None:
    assert read_dataset(metadata).resolution == expected
