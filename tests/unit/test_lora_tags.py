"""read_tags: the most frequent tags per dataset folder and the trigger word candidates."""

import json
import time
from collections.abc import Mapping

import pytest

from anima_merger.core.lora_tag_frequency import MAX_TAG_ENTRIES
from anima_merger.core.lora_tags import (
    MAX_CANDIDATES_EXAMINED,
    MAX_CANDIDATES_SHOWN,
    MAX_FOLDERS_SHOWN,
    MAX_MATCH_CHARS,
    MAX_MATCH_WORDS,
    MAX_TOP_TAGS,
    TRIGGER_FRACTION,
    TagCount,
    read_tags,
)
from anima_merger.core.safety_types import Reliability


def meta(
    tags: Mapping[str, Mapping[str, int]], dirs: Mapping[str, int] | None = None, **more: str
) -> dict[str, str]:
    result = {"ss_tag_frequency": json.dumps(tags), **more}
    if dirs is not None:
        result["ss_dataset_dirs"] = json.dumps(
            {name: {"n_repeats": 1, "img_count": count} for name, count in dirs.items()}
        )
    return result


def kinds(info: object) -> dict[str, tuple[str, str | None]]:
    return {c.tag: (c.kind, c.matched_in) for c in info.candidates}  # type: ignore[attr-defined]


def test_without_the_key_the_state_is_absent() -> None:
    info = read_tags({}, "a.safetensors")
    assert info.state == "absent" and info.folders == () and info.candidates == ()
    assert info.reliability is Reliability.PROBABLE


@pytest.mark.parametrize(
    "text",
    ["not json", "[]", '{"a": {"t": "x"}}', '{"a": {"t": -3}}', "{" * 100000, "x" * 5_000_000],
)
def test_a_broken_text_is_unreadable_and_gives_no_tags(text: str) -> None:
    info = read_tags({"ss_tag_frequency": text}, "a.safetensors")
    assert info.state == "unreadable" and info.folders == () and info.candidates == ()
    assert info.folders_total == 0 and info.candidates_total == 0


def test_too_many_entries_are_unreadable() -> None:
    many = {"d": {str(n): 1 for n in range(MAX_TAG_ENTRIES + 1)}}
    assert read_tags(meta(many), "a.safetensors").state == "unreadable"


def test_an_empty_object_is_readable_and_has_no_folders() -> None:
    info = read_tags({"ss_tag_frequency": "{}"}, "a.safetensors")
    assert info.state == "ok" and info.folders == () and info.folders_total == 0


def test_each_folder_lists_its_most_frequent_tags_by_count_then_name() -> None:
    tags = {f"t{n:02d}": 100 - n for n in range(30)} | {"aaa": 85, "zzz": 85}
    info = read_tags(meta({"10_x": tags}, {"10_x": 100}), "a.safetensors")
    assert len(info.folders) == 1
    folder = info.folders[0]
    assert folder.folder == "10_x" and folder.tag_total == 32 and len(folder.tags) == MAX_TOP_TAGS
    assert folder.tags[0] == TagCount("t00", 100)
    names = [t.tag for t in folder.tags]
    assert names.index("aaa") < names.index("zzz")  # equal counts: by name
    counts = [t.count for t in folder.tags]
    assert counts == sorted(counts, reverse=True)


def test_the_image_count_comes_from_the_dataset_folders() -> None:
    info = read_tags(meta({"10_x": {"a": 40}}, {"10_x": 50}), "a.safetensors")
    assert len(info.folders) == 1
    folder = info.folders[0]
    assert folder.images == 50 and folder.images_estimated is False


@pytest.mark.parametrize("dirs", [None, {"other": 7}, {"10_x": 0}])
def test_without_an_image_count_the_largest_tag_count_stands_in_and_is_flagged(
    dirs: Mapping[str, int] | None,
) -> None:
    info = read_tags(meta({"10_x": {"a": 40, "b": 12}}, dirs), "a.safetensors")
    assert len(info.folders) == 1
    folder = info.folders[0]
    assert folder.images == 40 and folder.images_estimated is True


def test_a_folder_list_without_the_count_gives_an_estimate() -> None:
    broken = {"ss_tag_frequency": json.dumps({"10_x": {"a": 9}}), "ss_dataset_dirs": "{oops"}
    folders = read_tags(broken, "a.safetensors").folders
    assert len(folders) == 1
    folder = folders[0]
    assert folder.images == 9 and folder.images_estimated is True


def test_a_folder_without_tags_has_no_image_count() -> None:
    folders = read_tags(meta({"10_x": {}}), "a.safetensors").folders
    assert len(folders) == 1
    folder = folders[0]
    assert folder.images is None and folder.tags == () and folder.tag_total == 0


def test_candidates_are_tags_in_at_least_95_percent_of_the_images() -> None:
    assert TRIGGER_FRACTION == 0.95
    tags = {"always": 100, "nearly": 95, "almost": 94, "half": 50}
    info = read_tags(meta({"1_x": tags}, {"1_x": 100}), "a.safetensors")
    assert set(kinds(info)) == {"always", "nearly"}
    nearly = next((c for c in info.candidates if c.tag == "nearly"), None)
    assert nearly is not None
    assert nearly.count == 95 and nearly.images == 100 and nearly.fraction == pytest.approx(0.95)
    assert nearly.folder == "1_x"
    assert info.candidates_total == 2


@pytest.mark.parametrize(
    ("file_name", "output", "folder", "matched"),
    [
        ("whatever.safetensors", "ACL_v2", "5_misc", "output name"),
        ("acl-style.safetensors", None, "5_misc", "file name"),
        ("whatever.safetensors", None, "10_acl", "folder name"),
        ("ACL.safetensors", "other", "10_misc", "file name"),
        ("acl.v3.safetensors", None, "5_misc", "file name"),
        ("acl12.safetensors", None, "5_misc", "file name"),
        ("my acl lora.safetensors", None, "5_misc", "file name"),
    ],
)
def test_a_candidate_in_the_names_is_a_likely_trigger(
    file_name: str, output: str | None, folder: str, matched: str
) -> None:
    extra = {} if output is None else {"ss_output_name": output}
    info = read_tags(meta({folder: {"acl": 10, "solo": 10}}, {folder: 10}, **extra), file_name)
    assert kinds(info).get("acl") == ("likely_trigger", matched)
    assert kinds(info).get("solo") == ("always_in_captions", None)


@pytest.mark.parametrize(
    "file_name",
    ["aclu.safetensors", "macl.safetensors", "a_c_l.safetensors", "safetensors.safetensors"],
)
def test_a_part_of_a_word_is_not_a_match(file_name: str) -> None:
    info = read_tags(meta({"5_misc": {"acl": 10}}, {"5_misc": 10}), file_name)
    assert kinds(info) == {"acl": ("always_in_captions", None)}


def test_the_extension_of_the_file_name_is_not_a_word() -> None:
    info = read_tags(meta({"5_misc": {"safetensors": 10}}, {"5_misc": 10}), "a.safetensors")
    assert kinds(info).get("safetensors") == ("always_in_captions", None)


def test_a_tag_of_several_words_matches_a_run_of_words_of_the_name() -> None:
    tags = {"red hair": 10, "red_eyes": 10, "1girl": 10}
    info = read_tags(meta({"5_misc": tags}, {"5_misc": 10}), "red-hair_girl.safetensors")
    assert kinds(info).get("red hair", ("", None))[0] == "likely_trigger"
    assert kinds(info).get("red_eyes", ("", None))[0] == "always_in_captions"
    assert kinds(info).get("1girl", ("", None))[0] == "always_in_captions"  # digits never match


def test_the_output_name_is_ignored_when_it_is_not_plain_text() -> None:
    info = read_tags(
        meta({"5_misc": {"acl": 10}}, {"5_misc": 10}, ss_output_name="acl‮"), "x.safetensors"
    )
    assert kinds(info).get("acl", ("", None))[0] == "always_in_captions"


def test_likely_triggers_come_first_then_the_most_frequent() -> None:
    tags = {"zzz": 10, "solo": 10, "acl": 10, "1girl": 10}
    info = read_tags(meta({"5_acl": tags}, {"5_acl": 10}), "x.safetensors")
    assert [c.tag for c in info.candidates] == ["acl", "1girl", "solo", "zzz"]


def test_candidates_are_bounded_with_the_exact_total() -> None:
    tags = {f"t{n:03d}": 10 for n in range(MAX_CANDIDATES_SHOWN + 25)}
    info = read_tags(meta({"5_misc": tags}, {"5_misc": 10}), "x.safetensors")
    assert len(info.candidates) == MAX_CANDIDATES_SHOWN
    assert info.candidates_total == MAX_CANDIDATES_SHOWN + 25


def test_folders_are_bounded_with_the_exact_total() -> None:
    tags = {f"{n}_f": {"a": 1} for n in range(MAX_FOLDERS_SHOWN + 5)}
    info = read_tags(meta(tags), "x.safetensors")
    assert len(info.folders) == MAX_FOLDERS_SHOWN and info.folders_total == MAX_FOLDERS_SHOWN + 5


def test_text_from_the_file_is_escaped_and_shortened() -> None:
    tags = {"5_a‮b": {"evil\x07tag" + "x" * 500: 10}}
    info = read_tags(meta(tags, {"5_a‮b": 10}), "x.safetensors")
    assert len(info.folders) == 1 and len(info.candidates) == 1
    assert info.folders[0].folder == "5_a<U+202E>b"
    shown = info.folders[0].tags[0].tag
    assert shown.startswith("evil<U+0007>tagxxx") and len(shown) == 80
    assert info.candidates[0].tag == shown and info.candidates[0].folder == "5_a<U+202E>b"


def test_the_folders_of_the_candidates_are_the_ones_of_their_own_counts() -> None:
    tags = {"5_a": {"x": 10}, "5_b": {"x": 1, "y": 10}}
    info = read_tags(meta(tags, {"5_a": 10, "5_b": 10}), "f.safetensors")
    assert [(c.folder, c.tag) for c in info.candidates] == [("5_a", "x"), ("5_b", "y")]


def test_with_an_estimated_count_only_tags_matching_a_name_are_candidates() -> None:
    tags = {"acl": 10, "solo": 10, "1girl": 9}
    info = read_tags(meta({"5_misc": tags}), "acl.safetensors")  # no img_count anywhere
    assert [(c.tag, c.kind, c.images_estimated) for c in info.candidates] == [
        ("acl", "likely_trigger", True)
    ]
    assert info.candidates_total == 1


def test_with_a_declared_count_the_candidates_are_not_estimated() -> None:
    info = read_tags(meta({"5_misc": {"acl": 10, "solo": 10}}, {"5_misc": 10}), "acl.safetensors")
    assert [(c.tag, c.images_estimated) for c in info.candidates] == [
        ("acl", False),
        ("solo", False),
    ]


def only_kind(file_name: str, tag: str, folder: str = "5_misc", **extra: str) -> str | None:
    info = read_tags(meta({folder: {tag: 10}}, {folder: 10}, **extra), file_name)
    return info.candidates[0].kind if info.candidates else None


@pytest.mark.parametrize(
    ("file_name", "tag", "folder", "extra", "expected"),
    [
        # names split only on _ - . and space; digits stay in the word
        ("acl12.safetensors", "acl", "5_misc", {}, "likely_trigger"),  # trailing digits stripped
        ("mychar2.safetensors", "mychar", "5_misc", {}, "likely_trigger"),
        ("abc2.safetensors", "abc2", "5_misc", {}, "likely_trigger"),  # a tag with digits
        ("1girl-lora.safetensors", "1girl", "5_misc", {}, "likely_trigger"),
        ("girl.safetensors", "1girl", "5_misc", {}, "always_in_captions"),
        ("acl3d.safetensors", "acl", "5_misc", {}, "always_in_captions"),  # digits in the middle
        ("aclu.safetensors", "acl", "5_misc", {}, "always_in_captions"),
        # the repeat prefix of the folder is dropped; the epoch suffix of the file is dropped
        ("x.safetensors", "acl", "12_acl", {}, "likely_trigger"),
        ("x.safetensors", "12", "12_acl", {}, "always_in_captions"),
        ("x.safetensors", "acl", "acl_set", {}, "likely_trigger"),
        ("acl-000010.safetensors", "acl", "5_misc", {}, "likely_trigger"),
        ("x.safetensors", "acl", "5_misc", {"ss_output_name": "acl-000010"}, "likely_trigger"),
        ("x-000010.safetensors", "000010", "5_misc", {}, "always_in_captions"),
        ("my.acl.lora.safetensors", "acl", "5_misc", {}, "likely_trigger"),
        ("my_acl-v2.safetensors", "acl", "5_misc", {}, "likely_trigger"),
        ("redhair.safetensors", "red hair", "5_misc", {}, "always_in_captions"),
        ("red_hair2.safetensors", "red hair", "5_misc", {}, "likely_trigger"),
    ],
)
def test_names_are_matched_as_whole_words(
    file_name: str, tag: str, folder: str, extra: dict[str, str], expected: str
) -> None:
    assert only_kind(file_name, tag, folder, **extra) == expected


TIME_BOUND = 2.0


@pytest.mark.parametrize("name_chars", [500, 40_000, 1024 * 1024])
def test_a_huge_folder_name_with_many_tags_does_not_slow_the_analysis(name_chars: int) -> None:
    folder = "x" * name_chars
    tags = {f"tag{n}": 10 for n in range(2000)}
    metadata = {"ss_tag_frequency": json.dumps({folder: tags})}
    start = time.perf_counter()
    info = read_tags(metadata, "file.safetensors")
    assert time.perf_counter() - start < TIME_BOUND
    assert info.state == "ok"
    if name_chars <= 1000:
        assert info.folders_total == 1 and info.skipped_entries == 0
    else:
        assert info.folders_total == 0 and info.skipped_entries == 2000


def test_a_long_but_allowed_folder_name_with_declared_counts_is_fast_and_bounded() -> None:
    folder = "y" * 900
    tags = {f"tag{n}": 10 for n in range(5000)}
    metadata = meta({folder: tags}, {folder: 10})
    start = time.perf_counter()
    info = read_tags(metadata, "file.safetensors")
    assert time.perf_counter() - start < TIME_BOUND
    assert info.candidates_total == MAX_CANDIDATES_EXAMINED
    assert len(info.candidates) == MAX_CANDIDATES_SHOWN


def test_only_the_most_frequent_candidates_of_a_folder_are_examined() -> None:
    tags = {f"t{n:04d}": 100 for n in range(MAX_CANDIDATES_EXAMINED)} | {"zzz_rare": 96}
    info = read_tags(meta({"5_f": tags}, {"5_f": 100}), "zzz_rare.safetensors")
    assert info.candidates_total == MAX_CANDIDATES_EXAMINED
    assert "zzz_rare" not in {c.tag for c in info.candidates}


def test_names_and_tags_that_are_too_long_or_have_too_many_words_are_not_matched() -> None:
    long_word = "a" * (MAX_MATCH_CHARS + 1)
    assert only_kind(f"{long_word}.safetensors", long_word) == "always_in_captions"
    ok_word = "a" * MAX_MATCH_CHARS
    assert only_kind(f"{ok_word}.safetensors", ok_word) == "likely_trigger"
    many = "_".join("w" for _ in range(MAX_MATCH_WORDS + 1))
    assert only_kind(f"{many}.safetensors", "w") == "always_in_captions"
    enough = "_".join("w" for _ in range(MAX_MATCH_WORDS))
    assert only_kind(f"{enough}.safetensors", "w") == "likely_trigger"
    tag_many = " ".join("w" for _ in range(MAX_MATCH_WORDS + 1))
    assert only_kind(f"{tag_many.replace(' ', '_')}.safetensors", tag_many) == "always_in_captions"


def test_the_entries_left_out_by_the_name_limit_are_counted() -> None:
    tags = {"ok": {"a": 10, "t" * 1001: 10}}
    info = read_tags(meta(tags, {"ok": 10}), "x.safetensors")
    assert info.skipped_entries == 1 and info.folders[0].tag_total == 1
