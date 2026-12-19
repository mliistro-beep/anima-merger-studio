"""Every option and positional argument of the real command line has a card, in both languages.

Key scheme: an option is `<command>.<long option without -->`; a positional argument is
`<command>.<dest>` with underscores turned into hyphens (`merge.models`).

`PENDING_COMMANDS` lists the commands whose cards are not written yet. M4.10 must empty it: a
command that stays here has options the user meets without an explanation.
"""

import argparse
import re
import tomllib
from importlib import resources
from pathlib import Path

import pytest

import anima_merger
from anima_merger.cli import build_parsers
from anima_merger.guide import Card, Guide, available_languages, load_guide
from anima_merger.guide.topics import TOPICS


def all_texts(card: Card) -> list[str]:
    values = [part for item in card.values or () for part in (item.name, item.text)]
    return [card.title, card.what, card.effect, card.when or "", card.details or "", *values]


PENDING_COMMANDS: frozenset[str] = frozenset()  # emptied in M4.10d2: every command has its cards
WRITTEN_COMMANDS = frozenset(
    {
        "gui",
        "inspect",
        "blockmap",
        "recipe",
        "merge",
        "bake",
        "lora-merge",
        "lora-resize",
        "extract",
        "convert",
        "remap",
        "analyze",
        "compare",
        "compat",
        "compat-fix",
        "generate",
        "grid",
        "blocks",
        "explore",
        "setup",
        "models",
        "library",
        "history",
        "license",
    }
)


def _long_options(parser: argparse.ArgumentParser) -> set[str]:
    return {
        option[2:]
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--") and option != "--help"
    }


def _argument_names(parser: argparse.ArgumentParser) -> set[str]:
    positionals = {
        action.dest.replace("_", "-")
        for action in parser._actions
        if not action.option_strings and action.dest != "help"
    }
    return _long_options(parser) | positionals


def _commands() -> dict[str, argparse.ArgumentParser]:
    root = build_parsers()[0]
    for action in root._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    raise AssertionError("the parser has no subcommands")


COMMANDS = _commands()


def _option_keys(guide: Guide, command: str) -> set[str]:
    return {card.key for card in guide.cards_of(command) if card.kind == "option"}


def test_the_parser_has_the_commands_this_test_knows() -> None:
    assert set(COMMANDS) == PENDING_COMMANDS | WRITTEN_COMMANDS


def test_pending_and_written_commands_do_not_overlap() -> None:
    assert not PENDING_COMMANDS & WRITTEN_COMMANDS


@pytest.mark.parametrize("language", available_languages())
@pytest.mark.parametrize("command", sorted(set(COMMANDS) - PENDING_COMMANDS))
def test_every_option_and_positional_has_an_option_card(language: str, command: str) -> None:
    expected = {f"{command}.{name}" for name in _argument_names(COMMANDS[command])}

    assert _option_keys(load_guide(language), command) == expected


@pytest.mark.parametrize("language", available_languages())
def test_no_card_is_for_an_unknown_command_or_a_pending_one(language: str) -> None:
    commands = set(load_guide(language).commands())

    assert commands <= set(COMMANDS) | TOPICS
    assert not commands & PENDING_COMMANDS


def test_no_topic_has_the_name_of_a_command() -> None:
    assert not TOPICS & set(COMMANDS)


@pytest.mark.parametrize("language", available_languages())
def test_a_topic_holds_no_option_card(language: str) -> None:
    guide = load_guide(language)
    for topic in TOPICS:
        assert guide.cards_of(topic, "option") == (), topic


@pytest.mark.parametrize("language", available_languages())
def test_no_option_card_refers_to_a_missing_argument(language: str) -> None:
    guide = load_guide(language)
    for command in set(guide.commands()) - TOPICS:  # a topic has no option card: tested above
        real = {f"{command}.{name}" for name in _argument_names(COMMANDS[command])}
        assert _option_keys(guide, command) <= real


# Commands without a page: their cards can only speak of the command line (decision 2 of M4.10d).
# `setup` and `models` have the Runtime e modelli window, which opens only limit cards of theirs.
COMMANDS_WITHOUT_PAGE = frozenset({"inspect", "blockmap", "recipe", "gui", "setup", "models"})
_OPTION_IN_TEXT = re.compile(r"--[a-z][a-z0-9-]*")


def _our_options() -> set[str]:
    return {f"--{name}" for parser in COMMANDS.values() for name in _long_options(parser)}


@pytest.mark.parametrize("language", available_languages())
def test_the_cards_of_a_page_name_its_fields_not_the_options(language: str) -> None:
    """The window adds the option on a line of its own (decision 1): the text speaks of the
    fields. An option of another program (ComfyUI --fp32-unet) may be named."""
    guide = load_guide(language)
    ours = _our_options()
    for command in set(guide.commands()) - COMMANDS_WITHOUT_PAGE:
        for card in guide.cards_of(command):
            named = {m for text in all_texts(card) for m in _OPTION_IN_TEXT.findall(text)}
            assert not named & ours, (card.key, sorted(named & ours))


def test_italian_and_english_have_exactly_the_same_cards() -> None:
    italian, english = load_guide("it"), load_guide("en")

    assert italian.card_keys() == english.card_keys()
    for key in italian.card_keys():
        assert italian.card(key).kind == english.card(key).kind
        assert italian.card(key).reliability == english.card(key).reliability
        assert (italian.card(key).details is None) == (english.card(key).details is None)


def test_the_data_files_have_the_same_names_in_both_languages() -> None:
    root = resources.files("anima_merger.guide") / "texts"
    names = {
        language: sorted(item.name for item in (root / language).iterdir())
        for language in available_languages()
    }

    assert names["it"] == names["en"]


def test_cards_do_not_contain_emojis_or_placeholders() -> None:
    forbidden = re.compile("[\U0001f300-\U0001faff☀-➿]|TODO|FIXME|XXX")
    levels = re.compile(r"\bR, X(,| and| or| e| o) XXX\b")  # the levels of Civitai images
    for language in available_languages():
        guide = load_guide(language)
        for key in guide.card_keys():
            card = guide.card(key)
            text = levels.sub("", " ".join(all_texts(card)))
            assert not forbidden.search(text), key


def test_italian_texts_use_accents_not_apostrophes() -> None:
    wrong = re.compile(r"\b(e'|perche'|piu'|cosi'|puo'|gia'|pero'|cioe')(?=\W|$)", re.IGNORECASE)
    guide = load_guide("it")
    for key in guide.card_keys():
        card = guide.card(key)
        text = " ".join(all_texts(card))
        assert not wrong.search(text), key


def test_package_data_glob_matches_exactly_the_loaded_files() -> None:
    with (Path(__file__).parents[2] / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    patterns = [
        pattern
        for pattern in data["tool"]["setuptools"]["package-data"]["anima_merger"]
        if pattern.startswith("guide/texts/")
    ]
    assert patterns == ["guide/texts/*/*.toml"]
    package = Path(anima_merger.__file__).parent

    shipped = {
        path.relative_to(package / "guide" / "texts").as_posix()
        for path in package.glob(patterns[0])
    }

    loaded = {
        f"{language}/{command}.toml"
        for language in available_languages()
        for command in load_guide(language).commands()
    }
    assert shipped == loaded
