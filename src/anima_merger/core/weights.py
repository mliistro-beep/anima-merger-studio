"""Block weights: how much of a model, or of a LoRA, each part of the transformer takes.

`BlockWeights` belongs to one architecture profile (the block count comes from the profile; no
block name is written by hand here: groups come from `profile.block_order`). It has five levels:

1. the global weight;
2. ranges of blocks (a convention: the blocks of a DiT are uniform, there is no IN/MID/OUT);
3. single blocks, plus the extra groups of `block_order` (x_embedder, t_embedder, llm_adapter,
   final_layer). A single block wins over the range it is in; the extras are not in any range
   and follow the global weight unless set;
4. component factors (self_attn, cross_attn, mlp, adaln; default 1), which multiply the weight
   of the main-block tensors of that component and do nothing for the extras;
5. single tensors, by canonical key: the value is used as it is.

The weight of a tensor is the single-tensor value if there is one, else the weight of its block
or group (block, else range, else global) times the factor of its component. So block 5 at 0.6
and mlp at 0.5 give 0.3 for the mlp of block 5.

Some tensors are copied from A and never blended: the groups the profile does not list in
`block_order` (the pos_embedder buffers of the 40 and 52 block generations, and the opaque
groups of a variant such as the Semantic Connector). `weight_for` gives None for them.

A weight is a finite number with an absolute value of at most `MAX_WEIGHT`: anything beyond is
nearly always a typo. Negative values are allowed. Whether values outside 0-1 make sense is the
business of the operation (see safety.py). Everything is immutable: `with_*` return new objects.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final, get_args

from anima_merger.core.arch import ArchProfile, Component, KeyInfo
from anima_merger.core.io import short_text
from anima_merger.core.weights_errors import (
    BlockCountMismatch,
    InvalidWeightRange,
    InvalidWeightValue,
    UnknownWeightName,
    WeightsError,
)
from anima_merger.core.weights_names import (
    MAX_WEIGHT,
    block_groups,
    check_value,
    extra_groups,
    group_help,
)

__all__ = [
    "COMPONENTS",
    "MAX_WEIGHT",
    "BlockCountMismatch",
    "BlockRange",
    "BlockWeights",
    "InvalidWeightRange",
    "InvalidWeightValue",
    "UnknownWeightName",
    "WeightsError",
    "block_groups",
    "check_value",
    "extra_groups",
    "group_help",
]

COMPONENTS: Final[tuple[Component, ...]] = get_args(Component)
_COPIED_KINDS = ("buffer", "opaque")

Target = str | KeyInfo
Pairs = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class BlockRange:
    """The blocks `first` to `last` (both included) share one weight."""

    first: int
    last: int
    value: float


@dataclass(frozen=True)
class _Ref:
    canonical: str
    group: str
    component: Component | None
    copied: bool


def _put(pairs: Pairs, name: str, value: float) -> Pairs:
    return (*(pair for pair in pairs if pair[0] != name), (name, value))


@dataclass(frozen=True)
class BlockWeights:
    """The weights of one operation for one profile; see the module text for the levels.

    The fields are checked and put in a canonical order at creation, so equal weights compare
    and hash equal whatever the order they were built in. Use the `with_*` methods to change.
    """

    profile: ArchProfile
    global_weight: float = 1.0
    ranges: tuple[BlockRange, ...] = ()
    blocks: Pairs = ()  # (group name, value): main blocks and extra groups
    components: tuple[tuple[Component, float], ...] = ()
    tensors: Pairs = ()  # (canonical key, value)
    _blocks: dict[str, float] = field(init=False, repr=False, compare=False)
    _tensors: dict[str, float] = field(init=False, repr=False, compare=False)
    _components: dict[str, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        profile = self.profile
        glob = check_value(self.global_weight, "the global weight")
        order = {name: index for index, name in enumerate(profile.block_order)}
        groups = _unique(self.blocks, "block or group", self._group)
        tensors = _unique(self.tensors, "tensor", self._tensor_name)
        comps = _unique(self.components, "component", self._component_name)
        ranges = self._checked_ranges()
        components = tuple(sorted(comps, key=lambda p: COMPONENTS.index(p[0])))
        for name, value in (*groups, *tensors, *comps):
            check_value(value, name)
        object.__setattr__(self, "global_weight", glob)
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "blocks", tuple(sorted(groups, key=lambda p: order[p[0]])))
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "tensors", tuple(sorted(tensors)))
        object.__setattr__(self, "_blocks", dict(self.blocks))
        object.__setattr__(self, "_tensors", dict(self.tensors))
        object.__setattr__(self, "_components", dict(self.components))
        self._check_products()

    # -- checks of the fields --------------------------------------------------------------

    def _check_products(self) -> None:
        """No block weight times a component factor may go beyond the limit of a weight."""
        for name in block_groups(self.profile):
            weight = self.group_weight(name)
            for component, factor in self.components:
                if abs(weight * factor) > MAX_WEIGHT:
                    raise InvalidWeightValue(
                        f"{name} has the weight {weight:g} and the {component} factor is "
                        f"{factor:g}: together they give {weight * factor:g} for the {component} "
                        f"of {name}, beyond the limit of {MAX_WEIGHT:g}. Lower the weight of "
                        f"{name} (or of what it inherits) or the {component} factor"
                    )

    def _group(self, name: object) -> str:
        if not isinstance(name, str) or name not in self.profile.block_order:
            raise UnknownWeightName(
                f"{short_text(name)} is not a block or group of this model: "
                f"{group_help(self.profile)}. Use one of them"
            )
        return name

    def _tensor_name(self, key: object) -> str:
        ref = self._ref(key)
        if ref.copied:
            raise UnknownWeightName(
                f"{short_text(key)} is copied from model A, not blended, so it cannot have a "
                "weight. Choose a tensor of the blocks or of the extra groups"
            )
        return ref.canonical

    def _component_name(self, name: object) -> str:
        if name not in COMPONENTS:
            raise UnknownWeightName(
                f"{short_text(name)} is not a component: the components are "
                f"{', '.join(COMPONENTS)}. Use one of them"
            )
        return str(name)

    def _checked_ranges(self) -> tuple[BlockRange, ...]:
        count = self.profile.block_count
        for item in self.ranges:
            if not isinstance(item, BlockRange) or not (
                _is_index(item.first) and _is_index(item.last)
            ):
                raise InvalidWeightRange(
                    f"a range of blocks needs whole block numbers, not {short_text(item)}. "
                    "Use block numbers such as 0 and 10"
                )
        ranges = tuple(sorted(self.ranges, key=lambda r: (r.first, r.last)))
        for item in ranges:
            if not 0 <= item.first <= item.last < count:
                raise InvalidWeightRange(
                    f"the range of blocks {item.first}-{item.last} is not inside this model: "
                    f"blocks are numbered 0 to {count - 1} and the first must not be after the "
                    f"last. Use block numbers from 0 to {count - 1}, the first not after the last"
                )
            check_value(item.value, f"blocks {item.first}-{item.last}")
        for before, after in zip(ranges, ranges[1:], strict=False):
            if after.first <= before.last:
                raise InvalidWeightRange(
                    f"the ranges {before.first}-{before.last} and {after.first}-{after.last} "
                    "overlap, so a block would have two weights. Use ranges that do not share "
                    "a block, or give the shared block its own value"
                )
        return ranges

    # -- changes: new objects ---------------------------------------------------------------

    def with_global(self, value: float) -> "BlockWeights":
        return replace(self, global_weight=value)

    def with_range(self, first: int, last: int, value: float) -> "BlockWeights":
        """Blocks `first` to `last` included; raises InvalidWeightRange if they overlap one."""
        return replace(self, ranges=(*self.ranges, BlockRange(first, last, value)))

    def with_block(self, block: int | str, value: float) -> "BlockWeights":
        """A main block (its index) or a group of `block_order` (its name, e.g. llm_adapter)."""
        return replace(self, blocks=_put(self.blocks, self._block_name(block), value))

    def with_component(self, component: Component, value: float) -> "BlockWeights":
        return replace(self, components=_put(self.components, component, value))  # type: ignore[arg-type]

    def with_tensor(self, key: str, value: float) -> "BlockWeights":
        return replace(self, tensors=_put(self.tensors, key, value))

    def _block_name(self, block: object) -> str:
        if isinstance(block, int) and not isinstance(block, bool):
            names = tuple(block_groups(self.profile))
            if not 0 <= block < len(names):
                raise UnknownWeightName(
                    f"block {block} does not exist: {group_help(self.profile)}. Use one of them"
                )
            return names[block]
        return self._group(block)

    # -- reading -----------------------------------------------------------------------------

    def _source(self, name: str) -> tuple[str, float]:
        """Where the weight of a group comes from (a label) and its value: block, range, global."""
        if name in self._blocks:
            return name, self._blocks[name]
        index = block_groups(self.profile).get(name)
        for item in self.ranges:
            if index is not None and item.first <= index <= item.last:
                return f"blocks {item.first}-{item.last}", item.value
        return "the global weight", self.global_weight

    def group_weight(self, name: str) -> float:
        """The weight of a block or group before the component factor: block, range, global."""
        self._group(name)
        return self._source(name)[1]

    def component_factor(self, component: Component) -> float:
        """The factor of a component (1 when not set)."""
        return self._components.get(component, 1.0)

    def weight_for(self, target: Target) -> float | None:
        """The weight of one tensor, or None when it is copied from A and never blended.

        `target` is a canonical key or the `KeyInfo` of a model. A key the profile does not
        have raises UnknownWeightName.
        """
        ref = self._ref(target)
        if ref.copied:
            return None
        if ref.canonical in self._tensors:
            return self._tensors[ref.canonical]
        factor = 1.0 if ref.component is None else self.component_factor(ref.component)
        return self.group_weight(ref.group) * factor

    def is_copied(self, target: Target) -> bool:
        """True for a tensor copied from A (never blended): `weight_for` gives None."""
        return self._ref(target).copied

    def _ref(self, target: object) -> _Ref:
        """What the profile positively knows about a tensor; anything else is refused."""
        if isinstance(target, KeyInfo):
            return self._ref_of_info(target)
        ref = self._ref_of_key(target) if isinstance(target, str) else None
        if ref is None:
            raise self._unknown_key(target)
        return ref

    def _ref_of_key(self, key: str) -> _Ref | None:
        profile = self.profile
        spec = profile.tensors.get(key)
        if spec is not None:
            copied = spec.kind in _COPIED_KINDS or spec.group not in profile.block_order
            return _Ref(spec.path, spec.group, spec.component, copied)
        group = next((g for g in profile.opaque_groups if key.startswith(g.key_prefix)), None)
        return None if group is None else _Ref(key, group.name, None, True)

    def _ref_of_info(self, info: KeyInfo) -> _Ref:
        # Only the canonical key is used, never the kind or group the KeyInfo claims: a KeyInfo
        # of another model must not be taken for a tensor that is copied.
        ref = self._ref_of_key(info.canonical)
        if ref is not None and (info.kind != "opaque" or ref.copied):
            return ref
        count = self.profile.block_count
        if info.block is not None and info.block >= count:
            raise BlockCountMismatch(
                f"the tensor {short_text(info.canonical)} belongs to block {info.block}, but "
                f"these weights are for a model with {count} blocks. Use weights made for the "
                "model this tensor comes from, or convert them to that generation first"
            )
        raise self._unknown_key(info.canonical)

    def _unknown_key(self, target: object) -> UnknownWeightName:
        profile = self.profile
        return UnknownWeightName(
            f"{short_text(target)} is not a tensor of the {profile.block_count}-block "
            f"{profile.generation.label} layout. Use a key without the file prefix, such as "
            "blocks.5.mlp.layer1.weight"
        )

    def ensure_for(self, profile: ArchProfile) -> None:
        """Raise BlockCountMismatch unless `profile` has the block count these weights are for."""
        mine, other = self.profile.block_count, profile.block_count
        if mine != other:
            raise BlockCountMismatch(
                f"these weights are for a model with {mine} blocks, but the model has {other}. "
                "Convert the weights to the other generation first, or build weights for "
                f"{other} blocks"
            )

    def effective_values(self) -> tuple[tuple[str, float], ...]:
        """The values that really reach tensors, each with where it comes from.

        One entry per group weight (labelled by its source: a block, a range or the global
        weight; the global weight only appears if some group inherits it), one per main-block
        source times each component factor that was set, and one per single tensor.
        """
        found: dict[str, float] = {}
        mains = block_groups(self.profile)
        for name in self.profile.block_order:
            label, value = self._source(name)
            found.setdefault(label, value)
            if name in mains:
                for component, factor in self.components:
                    found.setdefault(f"{label} x {component}", value * factor)
        found.update(self.tensors)
        return tuple(found.items())

    # -- storage -----------------------------------------------------------------------------

    def to_dict(self) -> dict[str, object]:
        """Plain data (numbers, strings, lists, dicts) for a recipe; `from_dict` reads it back."""
        return {
            "block_count": self.profile.block_count,
            "global": self.global_weight,
            "ranges": [{"first": r.first, "last": r.last, "value": r.value} for r in self.ranges],
            "blocks": dict(self.blocks),
            "components": dict(self.components),
            "tensors": dict(self.tensors),
        }

    @classmethod
    def from_dict(cls, profile: ArchProfile, data: Mapping[str, object]) -> "BlockWeights":
        """Weights from `to_dict` data, checked as untrusted: raises a WeightsError otherwise."""
        from anima_merger.core.weights_data import weights_from_dict  # keeps this file short

        return weights_from_dict(cls, profile, data)


def _is_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _unique(
    pairs: tuple[tuple[Any, float], ...], what: str, check: Callable[[Any], str]
) -> tuple[tuple[str, float], ...]:
    """The pairs with their names checked by `check`; a name given twice is an error."""
    seen: dict[str, float] = {}
    for name, value in pairs:
        key = check(name)
        if key in seen:
            raise WeightsError(
                f"the {what} {short_text(name)} is given twice, with two weights. "
                "Give each one a single weight"
            )
        seen[key] = value
    return tuple(seen.items())
