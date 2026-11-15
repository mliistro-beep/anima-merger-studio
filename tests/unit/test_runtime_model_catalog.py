"""The models the previews need: fixed names, sizes and SHA-256."""

from pathlib import Path

import pytest

from anima_merger.runtime.model_catalog import (
    CATALOG,
    TEXT_ENCODER,
    VAE,
    CatalogModel,
    UnknownModel,
    catalog_model,
)
from anima_merger.runtime.settings import LinkedModel


def test_the_catalog_has_the_text_encoder_and_the_vae() -> None:
    assert [model.key for model in CATALOG] == ["text_encoder", "vae"]
    assert TEXT_ENCODER.filename == "qwen_3_06b_base.safetensors"
    assert VAE.filename == "qwen_image_vae.safetensors"


def test_sizes_and_hashes_are_those_of_the_published_files() -> None:
    # The values of the Hugging Face LFS metadata, as in Lora Studio's catalog.
    assert TEXT_ENCODER.size == 1192135096
    assert TEXT_ENCODER.sha256 == (
        "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
    )
    assert VAE.size == 253806246
    assert VAE.sha256 == "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"


@pytest.mark.parametrize("model", CATALOG)
def test_every_entry_can_be_saved_as_a_link(model: CatalogModel) -> None:
    link = LinkedModel(
        key=model.key,
        path=Path("/models") / model.filename,
        size=model.size,
        sha256=model.sha256,
        mtime_ns=1,
    )
    assert link.key == model.key
    assert model.label


def test_a_model_is_found_by_its_key() -> None:
    assert catalog_model("vae") is VAE
    other = CatalogModel("tiny", "Tiny", "tiny.safetensors", 3, "ab" * 32)
    assert catalog_model("tiny", (other,)) is other


def test_an_unknown_key_is_an_error_that_lists_the_keys() -> None:
    with pytest.raises(UnknownModel) as caught:
        catalog_model("unet\x1b[31m")
    text = str(caught.value)
    assert "text_encoder, vae" in text
    assert "\x1b" not in text
