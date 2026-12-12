"""The words of the Merge page for the methods, the roles of the models and the presets (no Qt).

Simple mode offers three methods described in plain words: the blend (`weighted_sum`) and the two
automatic ones the plan names, Model Stock and cosine (`cosine_a`; `cosine_b` is the same with
the roles turned round and stays in Advanced mode). The plain words of each method and of "no
preset" are guide cards (`guide/texts/*/merge.toml`, read in the settings language); this module
keeps the labels, the order of the roles and the number of models.
"""

from typing import Final

from anima_merger.core.methods_registry import METHODS, method_info
from anima_merger.guide.present import card_words
from anima_merger.i18n import N_, t, tn
from anima_merger.viewmodel.merge_form import MODEL_SLOTS

SIMPLE_METHODS: Final = ("weighted_sum", "model_stock", "cosine_a")

_LABELS: Final = {
    "weighted_sum": N_("Blend"),
    "add_difference": N_("Add what B learned over C"),
    "slerp": N_("Blend along an arc"),
    "model_stock": N_("Automatic: Model Stock"),
    "cosine_a": N_("Automatic: cosine, A as reference"),
    "cosine_b": N_("Automatic: cosine, B as reference"),
}
# The roles the core names with a word (`MethodInfo.roles`; the others are the letters of the
# fields, shown as they are). A test keeps this table covering every word of the core.
_ROLES: Final = {
    "anchor": N_("anchor"),
    "other": N_("other"),
}
_FLAT: Final = "flat"
_FLAT_NOTE: Final = N_(
    "Only the Upper value counts: it is the weight of every block. With weighted_sum and slerp "
    "it is how much to take from B, and empty means 1, which gives B unchanged: write for "
    "example 0.5."
)
# What each preset does, in the words of the core (`Preset.description`: a test keeps them equal).
_PRESET_WORDS: Final = {
    "flat": N_("The same value everywhere: it does not depend on the position of the block."),
    "initial_blocks": N_(
        "High on the first third of the blocks by position, low on the rest. Only the position "
        "of the block is used: what the blocks do on Anima is not verified. The llm_adapter "
        "group is set by position like the others, independently of the cross-attention (to "
        "verify on Anima: see the open hypothesis in DOCS/anima-format.md)."
    ),
    "central_blocks": N_(
        "High on the middle third of the blocks by position, low on the rest. Only the position "
        "of the block is used: what the blocks do on Anima is not verified. The llm_adapter "
        "group is set by position like the others, independently of the cross-attention (to "
        "verify on Anima: see the open hypothesis in DOCS/anima-format.md)."
    ),
    "final_blocks": N_(
        "High on the last third of the blocks by position, low on the rest. Only the position "
        "of the block is used: what the blocks do on Anima is not verified. The llm_adapter "
        "group is set by position like the others, independently of the cross-attention (to "
        "verify on Anima: see the open hypothesis in DOCS/anima-format.md)."
    ),
    "ramp_up": N_(
        "Rises in a straight line from low at the first block to high at the last. Only the "
        "position of the block is used: what the blocks do on Anima is not verified. The "
        "llm_adapter group is set by position like the others, independently of the "
        "cross-attention (to verify on Anima: see the open hypothesis in DOCS/anima-format.md)."
    ),
    "ramp_down": N_(
        "Falls in a straight line from high at the first block to low at the last. Only the "
        "position of the block is used: what the blocks do on Anima is not verified. The "
        "llm_adapter group is set by position like the others, independently of the "
        "cross-attention (to verify on Anima: see the open hypothesis in DOCS/anima-format.md)."
    ),
}
_NO_PRESET_KEY: Final = "merge.limit.no-preset"


def _words_key(method: str) -> str:
    return f"merge.limit.method-{method.replace('_', '-')}"


def method_label(name: str) -> str:
    """`Blend (weighted_sum)`: the words first, the name the command line knows after them."""
    return f"{t(_LABELS[name])} ({name})"


def models_range(name: str) -> tuple[int, int]:
    """The least and the most models the page accepts for a method (it holds three fields)."""
    info = method_info(name)
    return info.min_inputs, MODEL_SLOTS if info.variable_count else info.min_inputs


def method_words(language: str, name: str) -> str:
    """What the method does in plain words (a guide card), and how many models it takes."""
    low, high = models_range(name)
    if low == high:
        takes = tn("It takes {count} model.", "It takes {count} models.", low)
    else:
        takes = t("It takes {low} to {high} models.", low=low, high=high)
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
    if role == letter:
        return letter
    return f"{letter} ({t(_ROLES[role]) if role in _ROLES else role})"


def preset_description(name: str) -> str:
    """What the preset `name` does, in the language of the app (a tooltip)."""
    return t(_PRESET_WORDS[name])


def preset_words(name: str, language: str) -> str:
    """What a preset does (the empty name is no preset: the words of a guide card). The flat
    preset adds what its one value means, since its default gives model B unchanged."""
    if not name:
        return card_words(language, _NO_PRESET_KEY)
    words = preset_description(name)
    return f"{words} {t(_FLAT_NOTE)}" if name == _FLAT else words
