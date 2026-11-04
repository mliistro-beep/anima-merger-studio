"""The compact string form of BlockWeights, in two forms.

The plain list is one number per entry of `profile.block_order`, in slider order:
`0.5,0.5,0.3,...`. The named form is a comma separated list of `name=number` items:

    global=0.5, blocks.0-10=0.3, blocks.12=0.9, final_layer=0.1, mlp=0.8,
    blocks.5.mlp.layer1.weight=0.25

A name is `global`, a range of blocks `blocks.A-B` (both included), a block or group of
`block_order`, a component, or the canonical key of a tensor. Numbers use a point as the decimal
separator. A text with an `=` is the named form, any other is the plain list.

A plain list pasted with decimal commas (`0,5,0,5,...` for `0.5,0.5,...`) has the right count and
would be read as other numbers, so a list of bare integers that looks like that is refused
(see `_looks_like_decimal_commas`); explicit decimals (`0.0,1.0`) always pass. The check is a
heuristic, not a proof: whatever shows the parsed text (the UI, from M4) must show the parsed
values back to the user before they are used. `format_weights`
writes the named form (everything that was set, nothing else) and `parse_weights` reads either,
so format then parse gives back equal weights. The text is untrusted: its size is limited and
what is echoed in a message is shortened.
"""

import re
from typing import Final

from anima_merger.core.arch import ArchProfile
from anima_merger.core.io import short_text
from anima_merger.core.weights import (
    COMPONENTS,
    BlockRange,
    BlockWeights,
    block_groups,
    extra_groups,
)
from anima_merger.core.weights_errors import WeightsTextError

MAX_TEXT_CHARS: Final = 20_000
# ASCII digits only (`\d` would take any Unicode digit) and capped lengths: the text is untrusted.
_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,30}\.?[0-9]{0,30}|\.[0-9]{1,30})(?:[eE][+-]?[0-9]{1,4})?")
_RANGE = re.compile(r"(.+)\.([0-9]{1,9})-([0-9]{1,9})")
_BARE_INTEGER = re.compile(r"[+-]?[0-9]{1,9}")
_POINT_HINT = "Numbers use a point as the decimal separator (0.5, not 0,5)"
_GLOBAL = "global"


def _error(problem: str, advice: str) -> WeightsTextError:
    return WeightsTextError(f"{problem}. {advice}")


def _number(item: str, where: str) -> float:
    if not _NUMBER.fullmatch(item):
        raise _error(
            f"{where} is {short_text(item)}, which is not a number",
            f"Write a plain number such as 0.5 or -0.3. {_POINT_HINT}",
        )
    return float(item)


def parse_weights(profile: ArchProfile, text: str) -> BlockWeights:
    """The weights of a compact string (named form or plain list); raises a WeightsError."""
    if not isinstance(text, str):
        raise _error(
            f"the weights text is {short_text(text)}, not text", "Give the weights as text"
        )
    if len(text) > MAX_TEXT_CHARS:
        raise _error(
            f"the weights text has {len(text)} characters, more than the {MAX_TEXT_CHARS} allowed",
            "Use a shorter text: name only the weights you want to change",
        )
    stripped = text.strip()
    if not stripped:
        raise _error(
            "the weights text is empty",
            "Write global=1 for the neutral weights, or a name=number list such as "
            "global=0.5, mlp=0.8",
        )
    if ";" in stripped:
        raise _error(
            "the text has a ';', but items are separated by commas",
            f"Separate the items with commas. {_POINT_HINT}",
        )
    items = [item.strip() for item in stripped.split(",")]
    if "=" in stripped:
        return _parse_named(profile, items)
    return _parse_list(profile, items)


def _parse_list(profile: ArchProfile, items: list[str]) -> BlockWeights:
    order = profile.block_order
    if len(items) != len(order):
        raise _error(
            f"the list needs one value for each slider of this {profile.block_count}-block "
            f"model: expected {len(order)} values, found {len(items)}",
            f"Give exactly {len(order)} values in the order of the sliders, or use the named "
            f"form (global=0.5, mlp=0.8). {_POINT_HINT}",
        )
    if _looks_like_decimal_commas(items):
        raise _error(
            "the list looks like numbers written with a decimal comma (0,5 for 0.5), which "
            "would be read as separate values: only whole numbers are in it, and some are "
            "above 1 or every other one is 0",
            f"Rewrite it with points, such as 0.5,0.5. {_POINT_HINT}",
        )
    values = [_number(item, f"value {index} of the list") for index, item in enumerate(items, 1)]
    return BlockWeights(profile, blocks=tuple(zip(order, values, strict=True)))


def _looks_like_decimal_commas(items: list[str]) -> bool:
    """True for bare integers that read like decimals split at their comma.

    Only lists made of bare integers (no point) qualify, and then either a magnitude above 1
    shows up, or the first of each pair is always 0 while the others are not all 0 (`0,5,0,3`).
    On/off lists such as `1,1,0,0` and explicit decimals such as `0.0,1.0` pass.
    """
    if not all(_BARE_INTEGER.fullmatch(item) for item in items):
        return False
    values = [int(item) for item in items]
    if any(abs(value) > 1 for value in values):
        return True
    return all(v == 0 for v in values[0::2]) and any(v != 0 for v in values[1::2])


def _parse_named(profile: ArchProfile, items: list[str]) -> BlockWeights:
    seen: set[str] = set()
    glob = 1.0
    ranges: list[BlockRange] = []
    blocks: list[tuple[str, float]] = []
    components: list[tuple[str, float]] = []
    tensors: list[tuple[str, float]] = []
    for item in items:
        name, value = _split(item)
        if name in seen:
            raise _error(
                f"the name {short_text(name)} is written twice",
                "Give each name a single value",
            )
        seen.add(name)
        number = _number(value, f"the value of {short_text(name)}")
        if name == _GLOBAL:
            glob = number
        elif (span := _range_of(profile, name)) is not None:
            ranges.append(BlockRange(span[0], span[1], number))
        elif name in profile.block_order:
            blocks.append((name, number))
        elif name in COMPONENTS:
            components.append((name, number))
        elif name in profile.tensors:
            tensors.append((name, number))
        else:
            raise _unknown(profile, name)
    return BlockWeights(
        profile,
        glob,
        tuple(ranges),
        tuple(blocks),
        tuple(components),  # type: ignore[arg-type]
        tuple(tensors),
    )


def _split(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise _error(
            f"the item {short_text(item)} has no name and no '='",
            f"Write every item as name=number, such as global=0.5. {_POINT_HINT}",
        )
    name, value = (part.strip() for part in item.split("=", 1))
    if not name or not value:
        raise _error(
            f"the item {short_text(item)} is missing its name or its number",
            "Write every item as name=number, such as global=0.5",
        )
    return name, value


def _block_stem(profile: ArchProfile) -> str:
    return next(iter(block_groups(profile))).rsplit(".", 1)[0]


def _range_of(profile: ArchProfile, name: str) -> tuple[int, int] | None:
    """The (first, last) of a `blocks.A-B` name; None when the name is not a range."""
    match = _RANGE.fullmatch(name)
    if match is None or match.group(1) != _block_stem(profile):
        return None
    first, last = int(match.group(2)), int(match.group(3))
    count = profile.block_count
    if first > last:
        raise _error(
            f"the range {short_text(name)} is reversed: the first block is after the last",
            f"Write the lower block first, for example {_block_stem(profile)}.{last}-{first}",
        )
    if last >= count:
        raise _error(
            f"the range {short_text(name)} goes past the last block: this model has {count} "
            f"blocks, numbered 0 to {count - 1}",
            "Use block numbers from 0 to " + str(count - 1),
        )
    return first, last


def _unknown(profile: ArchProfile, name: str) -> WeightsTextError:
    stem = _block_stem(profile)
    return _error(
        f"the name {short_text(name)} is not known",
        f"Use {_GLOBAL}, {stem}.N (N from 0 to {profile.block_count - 1}), {stem}.A-B, "
        f"{', '.join(extra_groups(profile))}, {', '.join(COMPONENTS)}, or the key of a tensor "
        "without the file prefix",
    )


def _show(value: float) -> str:
    return repr(float(value))


def format_weights(weights: BlockWeights) -> str:
    """The named form of the weights: what was set, so that `parse_weights` gives them back."""
    stem = _block_stem(weights.profile)
    parts = [f"{_GLOBAL}={_show(weights.global_weight)}"]
    parts += [f"{stem}.{r.first}-{r.last}={_show(r.value)}" for r in weights.ranges]
    for name, value in (*weights.blocks, *weights.components, *weights.tensors):
        parts.append(f"{name}={_show(value)}")
    return ", ".join(parts)


def format_weight_list(weights: BlockWeights) -> str:
    """The plain list: the weight of every slider in order (ranges and global folded in).

    Component factors and single tensors have no place in a list: they raise WeightsTextError.
    """
    if weights.components or weights.tensors:
        raise _error(
            "the plain list cannot hold component factors or single tensor weights",
            "Use the named form (format_weights) for these weights",
        )
    order = weights.profile.block_order
    return ",".join(_show(weights.group_weight(name)) for name in order)
