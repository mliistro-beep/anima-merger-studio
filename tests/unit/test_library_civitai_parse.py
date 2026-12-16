"""Reading the answers of Civitai: untrusted data, kept only in the shape the index allows."""

import pytest

from anima_merger.library import civitai_parse
from anima_merger.library.civitai_parse import (
    CivitaiAnswerError,
    facts_from_version,
    not_found,
    with_model,
)
from anima_merger.library.model import MAX_TEXT_CHARS, MAX_WORDS, CivitaiFacts
from tests.unit.civitai_helpers import MODEL_ID, OTHER_SHA, SHA, VERSION_ID, model_answer
from tests.unit.civitai_helpers import version_answer as answer

NOW = 1_700_000_000_000_000_000


def test_a_version_answer_gives_model_version_type_base_and_words() -> None:
    facts = facts_from_version(answer(), SHA, "com", NOW)
    assert facts.found and facts.site == "com" and facts.checked_at_ns == NOW
    assert (facts.model_id, facts.version_id) == (MODEL_ID, VERSION_ID)
    assert facts.model_name == "Not Artists Styles" and facts.version_name == "Abstract Painting"
    assert facts.model_type == "LORA" and facts.base_model == "Anima" and facts.nsfw is False
    assert facts.trained_words == ("abstractionism", "brush stroke", "traditional media")
    assert facts.creator is None and facts.tags == ()


def test_the_link_is_built_from_the_ids_on_the_site_where_it_was_found() -> None:
    facts = facts_from_version(answer(), SHA, "red", NOW)
    assert facts.url == f"https://civitai.red/models/{MODEL_ID}?modelVersionId={VERSION_ID}"
    assert not_found(SHA, "com", NOW).url is None


def test_not_found_is_kept_for_one_site() -> None:
    facts = not_found(SHA, "red", NOW)
    assert not facts.found and facts.site == "red" and facts.model_id is None


def test_the_model_answer_adds_the_creator_and_the_tags() -> None:
    facts = with_model(facts_from_version(answer(), SHA, "com", NOW), model_answer())
    assert facts.creator == "obuyb404" and facts.tags == ("anime", "style")


def test_a_model_answer_of_another_model_is_ignored() -> None:
    base = facts_from_version(answer(), SHA, "com", NOW)
    assert with_model(base, model_answer(id=1)) == base


def test_a_model_answer_with_odd_values_keeps_what_is_usable() -> None:
    base = facts_from_version(answer(), SHA, "com", NOW)
    facts = with_model(base, model_answer(creator="x", tags=["ok", 3, "", None, "a\x00b"]))
    assert facts.creator is None and facts.tags == ("ok", "a<U+0000>b")
    assert with_model(base, ["not", "a", "mapping"]) == base


@pytest.mark.parametrize(
    "broken",
    [
        [],
        "text",
        {"id": "1", "modelId": 2},
        {"id": 1},
        {"id": True, "modelId": 2},
        {"id": -1, "modelId": 2},
    ],
)
def test_an_answer_without_usable_ids_is_an_error(broken: object) -> None:
    with pytest.raises(CivitaiAnswerError, match="Civitai"):
        facts_from_version(broken, SHA, "com", NOW)


def test_an_answer_about_another_file_is_an_error() -> None:
    with pytest.raises(CivitaiAnswerError, match="another file"):
        facts_from_version(answer(sha=OTHER_SHA), SHA, "com", NOW)


def test_an_answer_whose_files_give_no_sha256_is_accepted() -> None:
    files = [{"name": "a.safetensors", "hashes": {"AutoV2": "ABC"}}, "junk"]
    assert facts_from_version(answer(files=files), SHA, "com", NOW).found


def test_texts_are_escaped_and_shortened() -> None:
    long = "x" * (MAX_TEXT_CHARS * 2)
    facts = facts_from_version(answer(name="a‮b", baseModel=long), SHA, "com", NOW)
    assert facts.version_name == "a<U+202E>b"
    assert facts.base_model is not None and len(facts.base_model) == MAX_TEXT_CHARS


def test_odd_fields_become_empty() -> None:
    odd = answer(name=3, baseModel="  ", trainedWords="word", model={"name": None, "nsfw": "no"})
    facts = facts_from_version(odd, SHA, "com", NOW)
    assert facts.version_name is None and facts.base_model is None
    assert facts.trained_words == () and facts.model_name is None and facts.nsfw is None
    assert facts_from_version(answer(model=[]), SHA, "com", NOW).model_type is None


def test_words_are_split_on_commas_without_repeats_and_bounded() -> None:
    many = [f"w{i}" for i in range(MAX_WORDS + 10)]
    facts = facts_from_version(answer(trainedWords=["a, b", "b", 7, *many]), SHA, "com", NOW)
    assert facts.trained_words[:3] == ("a", "b", "w0")
    assert len(facts.trained_words) == MAX_WORDS


def test_civitai_facts_are_strict_about_the_site() -> None:
    with pytest.raises(ValueError, match="site"):
        CivitaiFacts.model_validate(
            {"sha256": SHA, "site": "org", "checked_at_ns": NOW, "found": False}
        )


def test_an_answer_whose_files_give_no_sha256_is_not_verified() -> None:
    files = [{"name": "a.safetensors", "hashes": {"AutoV2": "ABC"}}]
    assert not facts_from_version(answer(files=files), SHA, "com", NOW).verified
    assert facts_from_version(answer(), SHA, "com", NOW).verified


def test_a_text_the_index_would_refuse_is_an_answer_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(civitai_parse, "escape_for_record", lambda text, limit: "a\x00")
    with pytest.raises(CivitaiAnswerError, match="Civitai"):
        facts_from_version(answer(), SHA, "com", NOW)


def test_the_images_of_the_answer_are_kept_with_level_and_size() -> None:
    images = [
        {
            "url": "https://image.civitai.com/a/b/width=832/1.jpeg",
            "nsfwLevel": 2,
            "width": 832,
            "height": 1216,
            "type": "image",
        },
        {
            "url": "https://image.civitai.com/a/c/original=true/2.mp4",
            "nsfwLevel": 1,
            "type": "video",
        },
        {"url": "https://elsewhere.example/3.jpeg", "nsfwLevel": 1},
        {"url": "https://image.civitai.com/a/d/4.png", "nsfwLevel": 3, "width": True},
        "not a mapping",
    ]
    facts = facts_from_version(answer(images=images), SHA, "com", NOW)
    first, fourth = facts.images
    assert first.url.endswith("/1.jpeg") and first.level == 2
    assert (first.width, first.height) == (832, 1216)
    assert fourth.level is None and fourth.width is None  # unknown level: never downloaded


def test_at_most_twenty_images_are_kept() -> None:
    from anima_merger.library.model import MAX_CIVITAI_IMAGES

    images = [{"url": f"https://image.civitai.com/a/{n}.png", "nsfwLevel": 1} for n in range(30)]
    facts = facts_from_version(answer(images=images), SHA, "com", NOW)
    assert len(facts.images) == MAX_CIVITAI_IMAGES == 20
