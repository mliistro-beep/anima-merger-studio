"""The metadata options of a LoRA merge, with untrusted metadata in the sources."""

import json
from pathlib import Path

import pytest

import anima_merger.core.lora_merge_metadata as metadata_module
from anima_merger.core.lora_merge_errors import MetadataTooLarge
from anima_merger.core.lora_merge_metadata import (
    MAX_COPY_KEY_CHARS,
    MAX_COPY_VALUE_CHARS,
    MAX_METADATA_BYTES,
    MAX_TAG_CHARS,
    MAX_TAG_ENTRIES,
    SourceMetadata,
    build_metadata,
    encoded_size,
)
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.safety_types import Code

RECIPE = '{"recipe":"x"}'


def source(name: str, **metadata: str) -> SourceMetadata:
    return SourceMetadata(Path(f"/models/{name}.safetensors"), metadata)


A = source(
    "a",
    ss_network_dim="8",
    ss_network_alpha="4",
    ss_base_model_version="anima",
    ss_network_module="networks.lora_anima",
    ss_tag_frequency=json.dumps({"set1": {"cat": 2, "dog": 1}}),
    sshs_model_hash="aa",
    sshs_legacy_hash="bb",
    **{"modelspec.hash_sha256": "cc", "modelspec.title": "A style", "anima_merger.recipe": "old"},
)
B = source(
    "b",
    ss_network_dim="16",
    ss_base_model_version="anima",
    ss_network_module="networks.other",
    ss_tag_frequency=json.dumps({"set1": {"cat": 3}, "set2": {"bird": 5}}),
)


def build(mode: MetadataMode, *sources: SourceMetadata, rank: int | None = 5) -> dict[str, str]:
    return dict(build_metadata(mode, sources or (A, B), RECIPE, rank=rank).metadata)


def test_merged_has_the_recipe_true_training_keys_and_summed_tags() -> None:
    meta = build(MetadataMode.MERGED)
    assert meta[RECIPE_KEY] == RECIPE
    assert meta["ss_network_dim"] == "5" and meta["ss_network_alpha"] == "5"
    assert meta["ss_base_model_version"] == "anima"
    assert "ss_network_module" not in meta  # the inputs disagree
    assert json.loads(meta["ss_tag_frequency"]) == {
        "set1": {"cat": 5, "dog": 1},
        "set2": {"bird": 5},
    }
    assert set(meta) == {
        RECIPE_KEY,
        "ss_network_dim",
        "ss_network_alpha",
        "ss_base_model_version",
        "ss_tag_frequency",
    }


def test_the_rank_is_left_out_when_the_modules_differ() -> None:
    meta = build(MetadataMode.MERGED, rank=None)
    assert "ss_network_dim" not in meta and "ss_network_alpha" not in meta


def test_minimal_has_no_tags() -> None:
    meta = build(MetadataMode.MINIMAL)
    assert "ss_tag_frequency" not in meta
    assert meta["ss_network_dim"] == "5" and RECIPE_KEY in meta


def test_first_copies_the_first_without_own_keys_hashes_and_stale_numbers() -> None:
    meta = build(MetadataMode.FIRST)
    assert meta[RECIPE_KEY] == RECIPE  # the new one, not "old"
    assert meta["modelspec.title"] == "A style"
    assert meta["ss_network_module"] == "networks.lora_anima"
    assert meta["ss_network_dim"] == "5" and meta["ss_network_alpha"] == "5"
    for gone in ("sshs_model_hash", "sshs_legacy_hash", "modelspec.hash_sha256"):
        assert gone not in meta
    assert json.loads(meta["ss_tag_frequency"]) == {"set1": {"cat": 2, "dog": 1}}


def test_first_drops_the_rank_it_cannot_state() -> None:
    meta = build(MetadataMode.FIRST, rank=None)
    assert "ss_network_dim" not in meta and "ss_network_alpha" not in meta


def test_all_prefixes_every_input_and_copies_no_own_key() -> None:
    meta = build(MetadataMode.ALL)
    assert meta["lora1.ss_network_dim"] == "8" and meta["lora2.ss_network_dim"] == "16"
    assert meta["lora1.modelspec.title"] == "A style"
    assert "lora1.anima_merger.recipe" not in meta
    assert meta[RECIPE_KEY] == RECIPE
    assert "ss_network_dim" not in meta


def test_no_option_copies_an_anima_merger_key_of_a_source() -> None:
    odd = source("c", **{"anima_merger.remapped_to_blocks": "40", "anima_merger.x": "y"})
    for mode in MetadataMode:
        meta = build(mode, odd)
        assert [k for k in meta if k.startswith("anima_merger.")] == [RECIPE_KEY]
        assert not any("anima_merger.remapped" in k for k in meta)


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[1, 2]",
        '{"set": 3}',
        '{"set": {"cat": "many"}}',
        '{"set": {"cat": 1.5}}',
        '{"set": {"cat": -1}}',
        '{"set": {"cat": true}}',
        '{"set": {"cat": 1000000000001}}',
        '{"set": {"cat": NaN}}',
        "[" * 5000,
        "",
    ],
)
def test_tags_that_are_not_the_expected_json_are_left_out_with_a_warning(bad: str) -> None:
    broken = source("bad", ss_tag_frequency=bad)
    result = build_metadata(MetadataMode.MERGED, (A, broken), RECIPE, rank=5)
    assert json.loads(result.metadata["ss_tag_frequency"]) == {"set1": {"cat": 2, "dog": 1}}
    text = next(t for t in result.warnings if "bad.safetensors" in t)
    assert "left out" in text


def test_no_readable_tags_at_all_gives_no_key() -> None:
    result = build_metadata(
        MetadataMode.MERGED, (source("bad", ss_tag_frequency="nope"),), RECIPE, rank=2
    )
    assert "ss_tag_frequency" not in result.metadata and result.warnings


def test_tags_that_are_too_long_or_too_many_are_unreadable() -> None:
    long_text = json.dumps({"set": {"t" * MAX_TAG_CHARS: 1}})
    many = json.dumps({"set": {str(n): 1 for n in range(MAX_TAG_ENTRIES + 1)}})
    for text in (long_text, many):
        result = build_metadata(
            MetadataMode.MERGED, (source("big", ss_tag_frequency=text),), RECIPE, rank=2
        )
        assert "ss_tag_frequency" not in result.metadata and len(result.warnings) == 1


def test_summed_tags_that_would_be_too_long_are_left_out() -> None:
    half = MAX_TAG_CHARS // 2 - 100
    one = source("one", ss_tag_frequency=json.dumps({"s": {"a" * half: 1}}))
    two = source("two", ss_tag_frequency=json.dumps({"s": {"b" * half: 1}}))
    three = source("three", ss_tag_frequency=json.dumps({"s": {"c" * half: 1}}))
    result = build_metadata(MetadataMode.MERGED, (one, two, three), RECIPE, rank=2)
    assert "ss_tag_frequency" not in result.metadata
    assert "too long" in result.warnings[0]
    assert result.findings[0].code is Code.METADATA_TAGS_TOO_LONG


def test_the_summed_tags_are_valid_json_even_with_odd_characters() -> None:
    odd = source("odd", ss_tag_frequency=json.dumps({"sét": {'a"b\\c\n☃': 1}}))
    meta = build(MetadataMode.MERGED, odd)
    assert json.loads(meta["ss_tag_frequency"]) == {"sét": {'a"b\\c\n☃': 1}}
    assert meta["ss_tag_frequency"].isascii()


@pytest.mark.parametrize("value", ["x" * 129, "a\x00b", "line\nbreak", "​hidden"])
def test_unplain_training_values_are_not_copied(value: str) -> None:
    odd = source("odd", ss_base_model_version=value, ss_network_module=value)
    result = build_metadata(MetadataMode.MINIMAL, (odd,), RECIPE, rank=5)
    assert "ss_base_model_version" not in result.metadata
    assert "ss_network_module" not in result.metadata
    assert len(result.warnings) == 1


def test_a_key_missing_from_one_input_is_not_kept() -> None:
    meta = build(MetadataMode.MINIMAL, source("a", ss_base_model_version="anima"), source("b"))
    assert "ss_base_model_version" not in meta


ASTRAL = "\U0001f600"  # one character, twelve in the JSON the writer builds (two escapes)


def test_the_size_is_the_json_the_writer_builds() -> None:
    meta = {"k\u00e9": '\U0001f600\n\t"\\'}
    expected = len(json.dumps(meta, ensure_ascii=True, separators=(",", ":"))) - 2
    assert encoded_size(meta) == expected


def test_all_refuses_metadata_whose_json_would_not_fit_a_header() -> None:
    # 700,000 characters, far below the limit as text, but 12 characters each in the header
    big = source("big", note=ASTRAL * (MAX_METADATA_BYTES // 12 + 10))
    assert len(big.metadata["note"]) < MAX_COPY_VALUE_CHARS
    for mode in (MetadataMode.ALL, MetadataMode.FIRST):
        with pytest.raises(MetadataTooLarge, match="merged or minimal"):
            build(mode, big)
    assert RECIPE_KEY in build(MetadataMode.MINIMAL, big)


def test_all_refuses_many_inputs_that_add_up_past_the_limit() -> None:
    big = source("big", note="x" * (3 * 1024 * 1024))
    with pytest.raises(MetadataTooLarge):
        build(MetadataMode.ALL, big, big, big, big, big)


def test_the_size_limit_leaves_room_for_the_tensor_entries() -> None:
    from anima_merger.core.io import MAX_HEADER_BYTES

    assert MAX_METADATA_BYTES <= MAX_HEADER_BYTES - 2 * 1024 * 1024


def test_tags_that_add_up_past_the_cap_stop_the_summing_early() -> None:
    half = MAX_TAG_ENTRIES // 2 + 1
    one = source("one", ss_tag_frequency=json.dumps({"s": {f"a{n}": 1 for n in range(half)}}))
    two = source("two", ss_tag_frequency=json.dumps({"s": {f"b{n}": 1 for n in range(half)}}))
    result = build_metadata(MetadataMode.MERGED, (one, two), RECIPE, rank=2)
    assert "ss_tag_frequency" not in result.metadata
    assert len(result.warnings) == 1 and "too long" in result.warnings[0]


def test_tags_that_are_long_only_once_escaped_are_left_out() -> None:
    # 400,000 characters as text, but twelve each in the JSON that is stored
    text = json.dumps({"s": {ASTRAL * 400_000: 1}}, ensure_ascii=False)
    assert len(text) < MAX_TAG_CHARS
    result = build_metadata(
        MetadataMode.MERGED, (source("a", ss_tag_frequency=text),), RECIPE, rank=2
    )
    assert "ss_tag_frequency" not in result.metadata
    assert len(result.warnings) == 1 and "too long" in result.warnings[0]


def test_the_same_tags_in_many_inputs_do_not_grow_the_total() -> None:
    same = source("s", ss_tag_frequency=json.dumps({"s": {f"a{n}": 1 for n in range(1000)}}))
    result = build_metadata(MetadataMode.MERGED, (same,) * 20, RECIPE, rank=2)
    assert json.loads(result.metadata["ss_tag_frequency"])["s"]["a0"] == 20


def test_the_tags_are_parsed_once_per_input(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real = metadata_module._parse_tags

    def spy(text: str) -> object:
        calls.append(text)
        return real(text)

    monkeypatch.setattr(metadata_module, "_parse_tags", spy)
    result = build_metadata(MetadataMode.MERGED, (A, B), RECIPE, rank=2)
    assert len(calls) == 2
    changed = result.with_recipe('{"new":1}')
    assert len(calls) == 2  # replacing the recipe does not parse anything again
    assert changed.metadata[RECIPE_KEY] == '{"new":1}' and result.metadata[RECIPE_KEY] == RECIPE
    assert changed.warnings == result.warnings
    assert {k: v for k, v in changed.metadata.items() if k != RECIPE_KEY} == {
        k: v for k, v in result.metadata.items() if k != RECIPE_KEY
    }


@pytest.mark.parametrize("mode", [MetadataMode.FIRST, MetadataMode.ALL])
def test_copied_entries_with_control_characters_or_excess_length_are_skipped_once(
    mode: MetadataMode,
) -> None:
    odd = source(
        "odd",
        good="kept\nwith\ttabs",
        bell="a\x07b",
        nul="\x00",
        c1="x\x85y",
        big="v" * (MAX_COPY_VALUE_CHARS + 1),
        tags_sized="t" * MAX_COPY_VALUE_CHARS,
        **{"k" * (MAX_COPY_KEY_CHARS + 1): "long key", "bad\x01key": "value"},
    )
    result = build_metadata(mode, (odd,), RECIPE, rank=2)
    prefix = "lora1." if mode is MetadataMode.ALL else ""
    assert result.metadata[prefix + "good"] == "kept\nwith\ttabs"
    assert result.metadata[prefix + "tags_sized"] == "t" * MAX_COPY_VALUE_CHARS
    for gone in ("bell", "nul", "c1", "big"):
        assert prefix + gone not in result.metadata
    assert not any(k.startswith(prefix + "k" * MAX_COPY_KEY_CHARS) for k in result.metadata)
    assert not any("bad" in k for k in result.metadata)
    (text,) = result.warnings
    assert "6 metadata entries" in text and "control characters" in text and "too long" in text
    assert "for example" in text and len(text) < 600


def test_ordinary_metadata_gives_no_copy_warning() -> None:
    assert build_metadata(MetadataMode.ALL, (A, B), RECIPE, rank=2).warnings == ()
    assert build_metadata(MetadataMode.FIRST, (A, B), RECIPE, rank=2).warnings == ()


def test_first_drops_the_network_args_of_the_source_and_all_keeps_them() -> None:
    src = source("n", ss_network_args='{"conv_dim": 4}', ss_network_dim="8")
    assert "ss_network_args" not in build(MetadataMode.FIRST, src)
    assert build(MetadataMode.ALL, src)["lora1.ss_network_args"] == '{"conv_dim": 4}'


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        (("x" * 129, "x" * 129), "not plain text"),
        (("a\x00b", "a\x00b"), "not plain text"),
        (("anima", "other"), "differ"),
        (("anima", None), "differ"),
    ],
)
def test_a_training_key_that_is_left_out_is_reported(
    values: tuple[str | None, str | None], reason: str
) -> None:
    sources = [
        source(name, **({} if value is None else {"ss_base_model_version": value}))
        for name, value in zip("ab", values, strict=True)
    ]
    for mode in (MetadataMode.MERGED, MetadataMode.MINIMAL):
        result = build_metadata(mode, sources, RECIPE, rank=2)
        assert "ss_base_model_version" not in result.metadata
        (text,) = result.warnings
        assert "ss_base_model_version" in text and reason in text


def test_a_training_key_that_no_input_has_is_not_reported() -> None:
    assert (
        build_metadata(MetadataMode.MINIMAL, (source("a"), source("b")), RECIPE, rank=2).warnings
        == ()
    )
    same = build_metadata(
        MetadataMode.MINIMAL,
        (source("a", ss_base_model_version="anima"),) * 2,
        RECIPE,
        rank=2,
    )
    assert same.warnings == () and same.metadata["ss_base_model_version"] == "anima"


def test_nothing_in_the_sources_is_changed() -> None:
    before = dict(A.metadata)
    build(MetadataMode.FIRST)
    build(MetadataMode.ALL)
    assert dict(A.metadata) == before


@pytest.mark.parametrize("bad", ["a\u202eb", "a\u200bb", "a\u2028b", "a\u2029b", "a\ue000b"])
def test_invisible_and_separator_characters_are_skipped_like_control_ones(bad: str) -> None:
    odd = source("odd", fine="kept\nwith\ttabs", value=bad, **{f"key{bad}": "v"})
    result = build_metadata(MetadataMode.FIRST, (odd,), RECIPE, rank=2)
    assert result.metadata["fine"] == "kept\nwith\ttabs"
    assert "value" not in result.metadata and not any(k.startswith("key") for k in result.metadata)
    (text,) = result.warnings
    assert "2 metadata entries" in text and "invisible" in text
