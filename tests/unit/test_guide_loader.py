"""Loading and looking up the explanation cards, from the package and from a folder."""

from pathlib import Path

import pytest

from anima_merger.core.errors import AnimaMergerError
from anima_merger.guide import (
    Guide,
    GuideError,
    MalformedGuideFile,
    UnknownGuideKey,
    UnknownGuideLanguage,
    available_languages,
    load_guide,
)
from anima_merger.guide.loader import read_guide

_CARD = """\
[[card]]
key = "{key}"
kind = "option"
title = "Strength"
what = "How strongly."
effect = "0 changes nothing."
when = "Lower it when too strong."
reliability = "certo"
"""


def _write(root: Path, language: str, command: str, text: str) -> None:
    folder = root / language
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{command}.toml").write_text(text, encoding="utf-8")


def test_the_package_ships_italian_and_english() -> None:
    assert available_languages() == ("en", "it")


def test_packaged_guide_looks_up_a_card_by_key() -> None:
    card = load_guide("it").card("bake.strength")

    assert card.key == "bake.strength"
    assert card.kind == "option"


def test_load_guide_is_cached_and_immutable() -> None:
    guide = load_guide("en")

    assert load_guide("en") is guide
    with pytest.raises(AttributeError):
        guide.language = "it"  # type: ignore[misc]
    with pytest.raises(TypeError):
        guide.cards["x"] = guide.card("bake.strength")  # type: ignore[index]


def test_unknown_language_lists_the_available_ones() -> None:
    with pytest.raises(UnknownGuideLanguage, match="'fr'.*en, it"):
        load_guide("fr")


@pytest.mark.parametrize("language", ["", "../it", "it/..", "IT"])
def test_odd_language_names_are_unknown_not_a_path(language: str) -> None:
    with pytest.raises(UnknownGuideLanguage):
        load_guide(language)


def test_unknown_key_says_what_to_do() -> None:
    guide = load_guide("en")

    with pytest.raises(UnknownGuideKey, match="bake.nothing") as caught:
        guide.card("bake.nothing")

    assert "for example 'bake.strength'" in str(caught.value)
    assert isinstance(caught.value, GuideError)
    assert isinstance(caught.value, AnimaMergerError)


def test_unknown_key_text_from_the_user_is_shortened() -> None:
    with pytest.raises(UnknownGuideKey) as caught:
        load_guide("en").card("x" * 500)

    assert len(str(caught.value)) < 400


def test_has_and_keys_and_commands() -> None:
    guide = load_guide("en")

    assert guide.has("merge.method")
    assert not guide.has("merge.nothing")
    assert "merge.method" in guide.card_keys()
    assert {"merge", "bake", "convert", "remap"} <= set(guide.commands())


def test_cards_of_returns_only_that_command_in_file_order() -> None:
    cards = load_guide("en").cards_of("remap")

    assert cards
    assert {card.command for card in cards} == {"remap"}
    assert cards == tuple(cards)


def test_cards_of_unknown_command_is_empty() -> None:
    assert load_guide("en").cards_of("nothing") == ()


def test_cards_of_can_be_limited_to_one_kind() -> None:
    guide = load_guide("en")

    limits = guide.cards_of("merge", kind="limit")

    assert limits
    assert {card.kind for card in limits} == {"limit"}
    assert len(guide.cards_of("merge", kind="option")) + len(limits) == len(guide.cards_of("merge"))
    assert guide.cards_of("merge", kind="error") == ()


def test_option_card_finds_an_option_and_a_positional() -> None:
    guide = load_guide("en")

    assert guide.option_card("bake", "strength").key == "bake.strength"
    assert guide.option_card("merge", "models").key == "merge.models"


def test_option_card_refuses_a_card_that_is_not_an_option() -> None:
    guide = load_guide("en")

    with pytest.raises(UnknownGuideKey, match="bake.nothing"):
        guide.option_card("bake", "nothing")
    with pytest.raises(UnknownGuideKey):
        guide.option_card("merge", "limit.largest-first")


def test_cards_of_a_guide_built_by_hand_cannot_be_changed_through_the_source(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "xx", "bake", _CARD.format(key="bake.strength"))
    card = read_guide(tmp_path, "xx").card("bake.strength")
    source = {card.key: card}

    guide = Guide("xx", source)
    source.clear()

    assert guide.card_keys() == ("bake.strength",)
    with pytest.raises(TypeError):
        guide.cards["x"] = card  # type: ignore[index]


def test_label_text_follows_the_language_of_the_guide() -> None:
    assert load_guide("en").label("probabile") == "probabile"


def test_label_of_a_language_without_labels_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "xx", "bake", _CARD.format(key="bake.strength"))

    with pytest.raises(UnknownGuideLanguage):
        read_guide(tmp_path, "xx").label("certo")


def test_read_guide_reads_a_folder(tmp_path: Path) -> None:
    _write(tmp_path, "xx", "bake", _CARD.format(key="bake.strength"))

    guide = read_guide(tmp_path, "xx")

    assert isinstance(guide, Guide)
    assert guide.language == "xx"
    assert guide.card_keys() == ("bake.strength",)


def test_files_that_are_not_toml_are_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "xx", "bake", _CARD.format(key="bake.strength"))
    (tmp_path / "xx" / "notes.txt").write_text("not a guide", encoding="utf-8")

    assert read_guide(tmp_path, "xx").card_keys() == ("bake.strength",)


def test_missing_root_is_an_unknown_language(tmp_path: Path) -> None:
    with pytest.raises(UnknownGuideLanguage):
        read_guide(tmp_path / "missing", "xx")


def test_broken_toml_names_the_file(tmp_path: Path) -> None:
    _write(tmp_path, "xx", "bake", "this is = = not toml")

    with pytest.raises(MalformedGuideFile, match=r"xx.bake\.toml") as caught:
        read_guide(tmp_path, "xx")

    assert "not valid TOML" in str(caught.value)


def test_file_that_is_not_utf8_names_the_file(tmp_path: Path) -> None:
    folder = tmp_path / "xx"
    folder.mkdir()
    (folder / "bake.toml").write_bytes(b"\xff\xfe\x00")

    with pytest.raises(MalformedGuideFile, match=r"xx.bake\.toml"):
        read_guide(tmp_path, "xx")


def test_invalid_card_names_the_file_and_the_field(tmp_path: Path) -> None:
    _write(tmp_path, "xx", "bake", _CARD.format(key="bake.strength").replace("certo", "sure"))

    with pytest.raises(MalformedGuideFile, match=r"xx.bake\.toml.*reliability"):
        read_guide(tmp_path, "xx")


def test_unknown_top_level_key_names_the_file(tmp_path: Path) -> None:
    _write(tmp_path, "xx", "bake", _CARD.format(key="bake.strength") + '\nextra = "x"\n')

    with pytest.raises(MalformedGuideFile, match=r"xx.bake\.toml"):
        read_guide(tmp_path, "xx")


def test_card_of_another_command_in_a_file_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "xx", "bake", _CARD.format(key="merge.strength"))

    with pytest.raises(MalformedGuideFile, match=r"xx.bake\.toml.*merge\.strength"):
        read_guide(tmp_path, "xx")


def test_duplicate_key_is_refused(tmp_path: Path) -> None:
    text = _CARD.format(key="bake.strength") * 2
    _write(tmp_path, "xx", "bake", text)

    with pytest.raises(MalformedGuideFile, match=r"bake\.strength.*twice"):
        read_guide(tmp_path, "xx")


@pytest.mark.parametrize("text", ["", "card = []\n"])
def test_file_without_cards_is_refused(tmp_path: Path, text: str) -> None:
    _write(tmp_path, "xx", "bake", text)

    with pytest.raises(MalformedGuideFile, match=r"xx.bake\.toml"):
        read_guide(tmp_path, "xx")


def test_a_file_that_cannot_be_read_says_so(tmp_path: Path) -> None:
    (tmp_path / "xx" / "bake.toml").mkdir(parents=True)

    with pytest.raises(MalformedGuideFile, match=r"xx.bake\.toml.*cannot be read.*reinstall"):
        read_guide(tmp_path, "xx")


def test_schema_error_names_the_card_key(tmp_path: Path) -> None:
    text = _CARD.format(key="bake.first") + _CARD.format(key="bake.second").replace("certo", "sure")
    _write(tmp_path, "xx", "bake", text)

    with pytest.raises(MalformedGuideFile, match=r"'bake\.second'.*reliability") as caught:
        read_guide(tmp_path, "xx")

    assert "bake.first" not in str(caught.value)


def test_schema_error_of_a_card_without_key_gives_its_position(tmp_path: Path) -> None:
    text = _CARD.format(key="bake.first") + _CARD.replace('key = "{key}"\n', "").format()
    _write(tmp_path, "xx", "bake", text)

    with pytest.raises(MalformedGuideFile, match=r"card #2.*key"):
        read_guide(tmp_path, "xx")


def test_error_of_the_whole_card_names_the_key(tmp_path: Path) -> None:
    text = _CARD.format(key="bake.error.x").replace('kind = "option"', 'kind = "error"')
    _write(tmp_path, "xx", "bake", text)

    with pytest.raises(MalformedGuideFile, match=r"'bake\.error\.x'.*when"):
        read_guide(tmp_path, "xx")


def test_a_folder_without_languages_says_to_reinstall(tmp_path: Path) -> None:
    with pytest.raises(UnknownGuideLanguage, match="no explanation texts.*Reinstall") as caught:
        read_guide(tmp_path, "it")

    assert "Choose one of" not in str(caught.value)


def test_card_with_values_is_read_from_a_file(tmp_path: Path) -> None:
    text = _CARD.format(key="bake.mode") + (
        '\n[[card.values]]\nname = "fast"\nreliability = "certo"\ntext = "Quick."\n'
    )
    _write(tmp_path, "xx", "bake", text)

    card = read_guide(tmp_path, "xx").card("bake.mode")

    assert card.values is not None
    assert card.values[0].name == "fast"
