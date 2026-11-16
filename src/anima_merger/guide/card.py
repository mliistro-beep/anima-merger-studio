"""The schema of one explanation card.

A card explains one thing the user can meet (an option, a positional argument, a limit, a warning
or an error) in plain words. It is data: the GUI and a terminal interface show the same cards.

Reliability rule: the `reliability` of a card is the WEAKEST claim on it, in the order
certo > probabile > da_verificare. If any sentence of the card (its effect, its advice, its
details or one of its named values) is only probable, the card is probabile; if any of them is not
verified on Anima, the card is da_verificare. A named value keeps its own label, and the card
label can never be stronger than one of them.
"""

import re
from typing import Annotated, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

Kind = Literal["option", "limit", "warning", "error"]
# certo = known for sure, probabile = known to work elsewhere or read from other code,
# da_verificare = nobody has checked it on Anima (shown as "da verificare su Anima").
Reliability = Literal["certo", "probabile", "da_verificare"]
# From the strongest to the weakest.
RELIABILITY_ORDER: tuple[Reliability, ...] = get_args(Reliability)

_NAME = r"[a-z0-9][a-z0-9-]*"
_OPTION_KEY = re.compile(rf"(?P<command>{_NAME})\.{_NAME}")
_OTHER_KEY = re.compile(rf"(?P<command>{_NAME})\.(?P<kind>[a-z]+)\.{_NAME}")

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def weakest(*labels: Reliability) -> Reliability:
    """The least known of the labels: the one a card carries when it holds all of them."""
    return max(labels, key=RELIABILITY_ORDER.index)


class CardValue(BaseModel):
    """One named value of an option (a method, a preset, a precision) with its own label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Text
    reliability: Reliability
    text: Text


class Card(BaseModel):
    """One explanation.

    `key` is `<command>.<long option without -->` for an option, `<command>.<dest>` (underscores
    turned into hyphens) for a positional argument and `<command>.<kind>.<name>` for the others.
    `when` says when to raise or lower an option: required for an option, None otherwise.
    `values` lists the named values of an option, each with its own label.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    kind: Kind
    title: Text
    what: Text  # one line, no jargon
    effect: Text  # the typical effect on the result
    when: Text | None = None
    reliability: Reliability  # the weakest claim on the card, see the module docstring
    details: Text | None = None
    values: tuple[CardValue, ...] | None = None

    @model_validator(mode="after")
    def _check_key_and_when(self) -> Self:
        if self.kind == "option":
            if _OPTION_KEY.fullmatch(self.key) is None:
                raise ValueError(
                    f"key {self.key!r} of an option card must be '<command>.<option>', "
                    "the long option without the dashes (for example 'bake.strength')"
                )
            if self.when is None:
                raise ValueError(
                    f"card {self.key!r} is an option, so 'when' must say when to raise or lower it"
                )
            return self
        found = _OTHER_KEY.fullmatch(self.key)
        if found is None or found.group("kind") != self.kind:
            raise ValueError(
                f"key {self.key!r} of a {self.kind} card must be '<command>.{self.kind}.<name>' "
                f"(for example 'bake.{self.kind}.some-name')"
            )
        if self.when is not None:
            raise ValueError(f"card {self.key!r} is not an option, so it has no 'when'")
        return self

    @model_validator(mode="after")
    def _check_values(self) -> Self:
        if self.values is None:
            return self
        if self.kind != "option" or not self.values:
            raise ValueError(
                f"card {self.key!r}: 'values' is a non-empty list and only for an option"
            )
        names = [item.name for item in self.values]
        for name in dict.fromkeys(names):
            if names.count(name) > 1:
                raise ValueError(f"card {self.key!r}: the value {name!r} appears twice")
        if (
            weakest(self.reliability, *(item.reliability for item in self.values))
            != self.reliability
        ):
            raise ValueError(
                f"card {self.key!r}: its label must be the weakest claim on it, so it cannot be "
                "stronger than one of its values"
            )
        return self

    @property
    def command(self) -> str:
        """The command the card belongs to: the part of the key before the first dot."""
        return self.key.split(".", 1)[0]
