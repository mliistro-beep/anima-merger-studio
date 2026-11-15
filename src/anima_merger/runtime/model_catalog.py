"""The model files the previews need besides the checkpoint: name, size and SHA-256.

The checkpoint is not here: a preview uses the one the user is working on. The text encoder and
the VAE are always the same two files, so a preview made today can be compared with one made
later: a file with another content is refused, whatever its name (runtime/model_check.py).

Sizes and hashes are those of the Hugging Face LFS metadata of `circlestone-labs/Anima`, the
same Anima LoRA Studio uses.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text


@dataclass(frozen=True)
class CatalogModel:
    """A model file the app knows: `key` names it in the settings file and on the command line,
    `filename` is the name it is published with."""

    key: str
    label: str
    filename: str
    size: int
    sha256: str


TEXT_ENCODER: Final = CatalogModel(
    "text_encoder",
    "Text encoder Qwen3 0.6B",
    "qwen_3_06b_base.safetensors",
    1192135096,
    "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
)
VAE: Final = CatalogModel(
    "vae",
    "VAE",
    "qwen_image_vae.safetensors",
    253806246,
    "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
)
CATALOG: Final[tuple[CatalogModel, ...]] = (TEXT_ENCODER, VAE)


class UnknownModel(AnimaMergerError):
    """The key names no model of the catalog."""


def catalog_model(key: str, catalog: Sequence[CatalogModel] = CATALOG) -> CatalogModel:
    """The model named `key`; UnknownModel, with the keys that exist, when there is none."""
    for model in catalog:
        if model.key == key:
            return model
    known = ", ".join(model.key for model in catalog)
    raise UnknownModel(f"{short_text(key)}: there is no model with this name. Use one of: {known}")
