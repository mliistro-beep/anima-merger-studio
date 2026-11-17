"""The words of the Merge page for the methods, the roles of the models and the presets (no Qt).

Simple mode offers three methods described in plain words: the blend (`weighted_sum`) and the two
automatic ones the plan names, Model Stock and cosine (`cosine_a`; `cosine_b` is the same with
the roles turned round and stays in Advanced mode). The plain words of each method and of "no
preset" are guide cards (`guide/texts/*/merge.toml`, read in the settings language); this module
keeps the labels, the order of the roles and the number of models.
"""

from typing import Final

from anima_merger.core.methods_registry import METHODS, method_info
from anima_merger.core.weights_presets import PRESETS
from anima_merger.guide.present import card_words
from anima_merger.viewmodel.merge_form import MODEL_SLOTS

SIMPLE_METHODS: Final = ("weighted_sum", "model_stock", "cosine_a")

_LABELS: Final = {
    "weighted_sum": "Blend",
    "add_difference": "Add what B learned over C",
    "slerp": "Blend along an arc",
    "model_stock": "Automatic: Model Stock",
    "cosine_a": "Automatic: cosine, A as reference",
    "cosine_b": "Automatic: cosine, B as reference",
}
_TAKES: Final = {
    "en": "It takes {count} models.",
    "it": "Richiede {count} modelli.",
}
_DEFAULT_LANGUAGE: Final = "en"
_NO_PRESET_KEY: Final = "merge.limit.no-preset"


def _words_key(method: str) -> str:
    return f"merge.limit.method-{method.replace('_', '-')}"


def method_label(name: str) -> str:
    """`Blend (weighted_sum)`: the words first, the name the command line knows after them."""
    return f"{_LABELS[name]} ({name})"


def models_range(name: str) -> tuple[int, int]:
    """The least and the most models the page accepts for a method (it holds three fields)."""
    info = method_info(name)
    return info.min_inputs, MODEL_SLOTS if info.variable_count else info.min_inputs


def method_words(language: str, name: str) -> str:
    """What the method does in plain words (a guide card), and how many models it takes."""
    low, high = models_range(name)
    count = f"{low}" if low == high else f"{low} to {high}"
    takes = _TAKES.get(language, _TAKES[_DEFAULT_LANGUAGE]).format(count=count)
    return f"{card_words(language, _words_key(name))} {takes}"


def method_names(*, simple: bool, current: str) -> tuple[str, ...]:
    """The methods to list: the three of Simple mode (plus the current one when it is another,
    so that switching mode never changes the choice), or all of them."""
    if not simple:
        return tuple(METHODS)
    return SIMPLE_METHODS if current in SIMPLE_METHODS else (*SIMPLE_METHODS, current)


def role_text(method: str, index: int) -> str:
    """`A`, or `A (anchor)` when the method names the role of the model at `index`."""
    letter = chr(ord("A") + index)
    roles = method_info(method).roles
    role = roles[min(index, len(roles) - 1)]
    return letter if role == letter else f"{letter} ({role})"


def preset_words(name: str, language: str) -> str:
    """What a preset does (the empty name is no preset: the words of a guide card)."""
    return PRESETS[name].description if name else card_words(language, _NO_PRESET_KEY)
