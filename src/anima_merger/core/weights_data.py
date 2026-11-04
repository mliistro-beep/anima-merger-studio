"""Read BlockWeights back from plain data (a recipe stored in a file): untrusted input."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from anima_merger.core.arch import ArchProfile
from anima_merger.core.io import short_text
from anima_merger.core.weights_errors import BlockCountMismatch, WeightsError

if TYPE_CHECKING:
    from anima_merger.core.weights import BlockWeights

_FIELDS = ("block_count", "global", "ranges", "blocks", "components", "tensors")
_RANGE_FIELDS = ("first", "last", "value")
_REDO = "The recipe is damaged or was edited by hand. Save the weights again from the app"


def _bad(what: str) -> WeightsError:
    return WeightsError(f"the stored weights are not valid: {what}. {_REDO}")


def _mapping(data: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = data.get(name, {})
    if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
        raise _bad(f"{name!r} must be a table of names and numbers, not {short_text(value)}")
    return value


def _pairs(data: Mapping[str, object], name: str) -> tuple[tuple[str, float], ...]:
    return tuple((key, value) for key, value in _mapping(data, name).items())  # type: ignore[misc]


def _ranges(data: Mapping[str, object]) -> list[tuple[object, object, object]]:
    items = data.get("ranges", [])
    if not isinstance(items, list | tuple):
        raise _bad(f"'ranges' must be a list, not {short_text(items)}")
    found = []
    for item in items:
        if not isinstance(item, Mapping) or set(item) != set(_RANGE_FIELDS):
            raise _bad(
                f"each range needs exactly {', '.join(_RANGE_FIELDS)}, not {short_text(item)}"
            )
        found.append((item["first"], item["last"], item["value"]))
    return found


def weights_from_dict(
    cls: "type[BlockWeights]", profile: ArchProfile, data: Mapping[str, object]
) -> "BlockWeights":
    """The weights of `to_dict` data for `profile`; raises WeightsError (or a subclass)."""
    from anima_merger.core.weights import BlockRange

    if not isinstance(data, Mapping):
        raise _bad(f"the data must be a table, not {short_text(data)}")
    unknown = sorted(str(key) for key in data if key not in _FIELDS)
    if unknown:
        raise _bad(f"unknown entries {short_text(unknown)}")
    count = data.get("block_count")
    if isinstance(count, bool) or not isinstance(count, int):
        raise _bad(f"'block_count' must be a whole number, not {short_text(count)}")
    if count != profile.block_count:
        raise BlockCountMismatch(
            f"these weights are for a model with {count} blocks, but the model has "
            f"{profile.block_count}. Convert the weights to the other generation first, or "
            f"build weights for {profile.block_count} blocks"
        )
    return cls(
        profile,
        global_weight=data.get("global", 1.0),  # type: ignore[arg-type]
        ranges=tuple(BlockRange(first, last, value) for first, last, value in _ranges(data)),  # type: ignore[arg-type]
        blocks=_pairs(data, "blocks"),
        components=_pairs(data, "components"),  # type: ignore[arg-type]
        tensors=_pairs(data, "tensors"),
    )
