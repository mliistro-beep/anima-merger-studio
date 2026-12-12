"""The lines of `library civitai`, `library civitai-site` and the Civitai part of `show`."""

from typing import Any

from anima_merger.cli_library_civitai import (
    CIVITAI_OFF,
    civitai_lines,
    lookup_lines,
    site_choice_lines,
)
from anima_merger.library.civitai_lookup import Lookup
from anima_merger.library.civitai_parse import facts_from_version, not_found, with_model
from anima_merger.library.model import CivitaiFacts
from tests.unit.civitai_helpers import MODEL_ID, SHA, model_answer, version_answer

NOW = 1_764_806_400 * 10**9  # 2025-12-04 00:00 UTC


def found(**changes: Any) -> CivitaiFacts:
    facts = facts_from_version(version_answer(**changes), SHA, "red", NOW)
    return with_model(facts, model_answer())


def test_the_off_message_says_how_to_turn_it_on_and_what_is_sent() -> None:
    assert "library civitai-site both" in CIVITAI_OFF and "SHA-256" in CIVITAI_OFF
    assert "nothing was sent" in CIVITAI_OFF


def test_each_choice_of_site_is_explained() -> None:
    assert "off" in site_choice_lines("off")[0]
    assert "civitai.com, then civitai.red" in site_choice_lines("both")[0]
    assert "civitai.red only" in site_choice_lines("red")[0]
    assert "civitai.com only" in site_choice_lines("com")[0]


def test_a_found_file_shows_name_creator_words_tags_and_link() -> None:
    text = "\n".join(civitai_lines((found(),)))
    assert "civitai.red" in text and "Not Artists Styles" in text and "Abstract Painting" in text
    assert "obuyb404" in text and "abstractionism, brush stroke" in text and "anime" in text
    assert f"https://civitai.red/models/{MODEL_ID}?modelVersionId=" in text
    assert "Anima" in text and "not Anima" not in text


def test_another_base_model_is_pointed_out() -> None:
    text = "\n".join(civitai_lines((found(baseModel="Pony"),)))
    assert "Pony, not Anima" in text


def test_a_found_file_without_optional_facts() -> None:
    bare = facts_from_version(
        version_answer(name=None, baseModel=None, trainedWords=[], model={}), SHA, "com", NOW
    )
    text = "\n".join(civitai_lines((bare,)))
    assert "civitai.com" in text and "Trigger words" not in text and "base model" not in text


def test_not_found_lists_each_site_asked() -> None:
    lines = civitai_lines((not_found(SHA, "com", NOW), not_found(SHA, "red", NOW)))
    assert "not found on civitai.com, civitai.red" in lines[0]


def test_never_asked() -> None:
    assert "not looked up" in civitai_lines(())[0]
    assert "anima-merger library civitai FILE" in civitai_lines(())[0]


def test_lookup_lines_count_and_list_problems() -> None:
    lines = lookup_lines(Lookup(found=2, not_found=1, skipped=1, problems=("a: b",)))
    text = "\n".join(lines)
    assert "2 found" in text and "1 not found" in text and "1 not in the Library" in text
    assert "a: b" in text


def test_lookup_lines_say_when_stopped_or_cancelled() -> None:
    assert "stopped" in "\n".join(lookup_lines(Lookup(stopped=True, problems=("x",))))
    assert "Stopped" in "\n".join(lookup_lines(Lookup(cancelled=True)))


def test_an_answer_not_verified_by_sha256_is_probable() -> None:
    files = [{"name": "a.safetensors", "hashes": {}}]
    bare = facts_from_version(version_answer(files=files), SHA, "com", NOW)
    assert "probable" in civitai_lines((bare,))[0] and "certain" not in civitai_lines((bare,))[0]


def test_a_found_answer_without_creator_says_it_is_asked_again() -> None:
    facts = facts_from_version(version_answer(), SHA, "com", NOW)
    unchecked = facts.model_copy(update={"model_checked": False})
    assert "asked again" in "\n".join(civitai_lines((unchecked,)))
