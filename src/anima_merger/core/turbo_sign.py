"""The one sign of a Turbo model or LoRA this app uses: the word "turbo" in a name (any case).

No imports, so the `inspect` command can use it without loading anything heavy. See
`core.safety_turbo` for what the sign means and how far it can be trusted (probable).
"""

from typing import Final

TURBO_WORD: Final = "turbo"


def has_turbo_word(text: str) -> bool:
    """True when `text` (a file name, a metadata key or value) has the word, in any case."""
    return TURBO_WORD in text.lower()


# The only metadata keys of a LoRA that are searched for the word: the names the training tools
# and the model specification give to the file. Never the tag frequencies or the dataset folders,
# whose words (the concepts trained) have nothing to do with how the file was made.
LORA_METADATA_KEYS: Final = ("ss_output_name", "ss_sd_model_name", "modelspec.title", "name")

LORA_NATURE: Final = (
    "A Turbo LoRA is meant to change how the denoising steps are handled; measured on one file "
    "only (anima-turbo-lora v0.2), its norm was about a tenth of a character LoRA and 41% of it "
    "sat in the adaLN modules, so this is not known for every Turbo LoRA (to verify on Anima), "
    "and the usual settings may differ"
)
LORA_LIMIT: Final = (
    "A Turbo LoRA that was renamed and has no such metadata cannot be recognized, because its "
    "keys look like those of any other LoRA"
)
