"""The merge methods as data: inputs, whether a preliminary pass is needed, plain description.

The GUI and the CLI read this table to list the methods and explain them. Descriptions are plain
words for users who are not experts. The reliability label says how far a claim is known:
"certo" (it is the plain math), "probabile" (known to work on other models), "da verificare su
Anima" (nobody has checked it on Anima images). Nothing here is presented as more than it is.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from anima_merger.core.methods_errors import UnknownMethod

Reliability = Literal["certo", "probabile", "da verificare su Anima"]


@dataclass(frozen=True)
class MethodInfo:
    """One method. `roles` name the inputs in order; for a variable-count method the last role
    can repeat and `min_inputs` is the least number of models in total. `needs_weights` is False
    for the automatic methods (cosine, Model Stock), which work out their own ratio per tensor:
    a global weight of 1, the full automatic result, is their natural default. For the others a
    default would be a guess, so a caller must ask the user for weights."""

    name: str
    roles: tuple[str, ...]
    min_inputs: int
    variable_count: bool
    needs_preliminary_pass: bool
    description: str
    reliability: Reliability
    needs_weights: (
        bool  # False: automatic, global weight 1 (the full result) is the natural default
    )


_CLOSE = (
    "On two close models it gives nearly the same as the weighted sum: measured on the real base "
    "v1.0 and aesthetic v1.1 pair (cosine about 0.9999, the two differ 0.3-0.6% in blocks), "
    "slerp and the weighted sum differ by 0.001%. "
)

_INFOS = (
    MethodInfo(
        "weighted_sum",
        ("A", "B"),
        2,
        False,
        False,
        "Weighted sum: each value is A * (1 - w) + B * w. At w = 0 you get A exactly and at "
        "w = 1 you get B exactly. The plain, predictable way to mix two models.",
        "certo",
        needs_weights=True,
    ),
    MethodInfo(
        "add_difference",
        ("A", "B", "C"),
        3,
        False,
        False,
        "Add difference: A + (B - C) * w. It takes what B learned on top of its base C and adds "
        "it to A (for example C = base, B = a fine-tune, A = another model). At w = 0 you get A "
        "exactly. It is the usual way to transplant a fine-tune in other model families, and "
        "it needs three models of the same family; its effect is unverified on Anima images.",
        "probabile",
        needs_weights=True,
    ),
    MethodInfo(
        "slerp",
        ("A", "B"),
        2,
        False,
        False,
        "Slerp: moves from A to B along an arc instead of a straight line, over the whole "
        "tensor, with the size interpolated linearly. " + _CLOSE + "The effect on images is "
        "unverified. If a tensor is zero, or A and B are almost the same or exactly opposite, "
        "the weighted sum is used for it.",
        "da verificare su Anima",
        needs_weights=True,
    ),
    MethodInfo(
        "model_stock",
        ("anchor", "other"),
        3,
        True,
        False,
        "Model Stock (arXiv 2403.19522): averages two or more fine-tunes and moves the anchor "
        "only as far as they agree with each other (a ratio t between 0 and 1 per tensor). "
        "If they point in different directions the anchor is kept. At w = 0 you get the anchor "
        "exactly. The paper tested other models: the effect on Anima images is unverified.",
        "da verificare su Anima",
        needs_weights=False,
    ),
    MethodInfo(
        "cosine_a",
        ("A", "B"),
        2,
        False,
        True,
        "Cosine, A as reference: needs a first pass to compare every tensor of A and B. Tensors "
        "that are alike stay as in A, the most different ones are taken from B. At w = 0 you "
        "get A exactly. The claim that this gives better results is unverified on Anima.",
        "da verificare su Anima",
        needs_weights=False,
    ),
    MethodInfo(
        "cosine_b",
        ("A", "B"),
        2,
        False,
        True,
        "Cosine, B as reference: like cosine A with the roles turned round: tensors that are "
        "alike are taken from B, the most different ones stay as in A. At w = 0 you get A "
        "exactly. The claim that this gives better results is unverified on Anima.",
        "da verificare su Anima",
        needs_weights=False,
    ),
)

METHODS: Mapping[str, MethodInfo] = MappingProxyType({info.name: info for info in _INFOS})


def method_info(name: str) -> MethodInfo:
    """The entry of a method; an unknown name raises `UnknownMethod` listing the choices."""
    try:
        return METHODS[name]
    except KeyError:
        raise UnknownMethod(
            f"there is no method called {name!r}. Choose one of: {', '.join(METHODS)}."
        ) from None


__all__ = ["METHODS", "MethodInfo", "Reliability", "UnknownMethod", "method_info"]
