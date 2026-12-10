"""The command line name of the argument a card explains (decision 1 of M4.10).

The text of a card speaks of the field of the page; the window adds, on a line of its own, the
option of the terminal that does the same (`--method`), or the placeholder of a positional argument
(`argument PATH`). The names are read from the real parsers, so they cannot drift from the CLI.
"""

import argparse
import functools
from collections.abc import Mapping
from types import MappingProxyType

_ARGUMENT_WORD: Mapping[str, str] = MappingProxyType({"it": "argomento", "en": "argument"})


@functools.cache
def _names() -> Mapping[str, tuple[bool, str]]:
    """Card key -> (positional, name) for every argument of every command."""
    # imported here: the parsers are needed only when a card is opened, and the CLI must not
    # depend on the guide when it starts
    from anima_merger.cli import command_parsers

    names: dict[str, tuple[bool, str]] = {}
    for command, parser in command_parsers().items():
        for key, name in _names_of(command, parser):
            if key in names:  # two arguments would share a card
                raise ValueError(f"two arguments of {command} have the card key {key}")
            names[key] = name
    return MappingProxyType(names)


def _names_of(command: str, parser: argparse.ArgumentParser) -> list[tuple[str, tuple[bool, str]]]:
    names: list[tuple[str, tuple[bool, str]]] = []
    for action in parser._actions:
        if action.dest == "help":
            continue
        for option in action.option_strings:
            if option.startswith("--"):  # each spelling has its own card
                names.append((f"{command}.{option[2:]}", (False, option)))
        if not action.option_strings:
            placeholder = action.metavar if isinstance(action.metavar, str) else action.dest
            names.append((f"{command}.{action.dest.replace('_', '-')}", (True, placeholder)))
    return names


def command_line_of(key: str, language: str) -> str | None:
    """How the command line names the argument of the card `key`; None for any other card."""
    found = _names().get(key)
    if found is None:
        return None
    positional, name = found
    if not positional:
        return name
    return f"{_ARGUMENT_WORD.get(language, _ARGUMENT_WORD['en'])} {name}"
