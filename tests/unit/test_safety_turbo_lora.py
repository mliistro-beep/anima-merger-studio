"""A LoRA that looks like a Turbo LoRA (file name, or a few metadata keys) gets a probable
warning. The LoRA is really parsed: its metadata travels on the parsed file."""

import dataclasses
import inspect
from collections.abc import Mapping
from pathlib import Path

import pytest

from anima_merger.core.safety import Code, Finding, Reliability, check_lora_on_checkpoint
from anima_merger.core.turbo_sign import LORA_METADATA_KEYS, LORA_NATURE
from tests.unit.safety_helpers import checkpoint, codes, lora
from tests.unit.weights_helpers import advice_smoke_check


def turbo_findings(
    tmp_path: Path, name: str = "lora.safetensors", metadata: Mapping[str, str] | None = None
) -> list[Finding]:
    model = checkpoint(tmp_path, 28)
    item = lora(tmp_path, 28, name=name, modules="with_adaln", metadata=metadata)
    report = check_lora_on_checkpoint(item, model)
    return [f for f in report.findings if f.code is Code.TURBO_LORA]


def test_the_word_in_the_file_name_of_a_lora_is_found_in_any_case(tmp_path: Path) -> None:
    (found,) = turbo_findings(tmp_path, "Anima-TURBO-lora-v0.2.safetensors")
    assert found.reliability is Reliability.PROBABLE
    assert "file name" in found.message


def test_the_message_states_the_measure_as_one_file_to_verify_and_not_as_a_rule(
    tmp_path: Path,
) -> None:
    (found,) = turbo_findings(tmp_path, "turbo.safetensors")
    for text in (
        "looks like a Turbo LoRA",
        "measured on one file",
        "about a tenth",
        "41%",
        "adaLN",
        "to verify on Anima",
        "usual settings",
        "renamed",
    ):
        assert text in found.message
    assert LORA_NATURE in found.message
    assert "certain" not in found.message and "is a Turbo LoRA" not in found.message
    assert "A Turbo LoRA changes" not in found.message
    assert advice_smoke_check(found.message)


@pytest.mark.parametrize("key", LORA_METADATA_KEYS)
def test_the_word_in_a_listed_metadata_key_is_found(tmp_path: Path, key: str) -> None:
    (found,) = turbo_findings(tmp_path, metadata={key: "Anima Turbo LoRA v1"})
    assert f"value of the metadata key {key!r}" in found.message
    assert "mix of Turbo and other models" not in found.message  # that is for checkpoints
    assert "LoRA" in found.message


def test_the_list_of_keys_is_small_and_fixed() -> None:
    assert LORA_METADATA_KEYS == ("ss_output_name", "ss_sd_model_name", "modelspec.title", "name")


@pytest.mark.parametrize(
    "metadata",
    [
        {"ss_tag_frequency": '{"img": {"turbo girl": 3}}'},
        {"ss_dataset_dirs": '{"10_turbo": {}}'},
        {"ss_output_name_extra": "turbo"},
        {"my_turbo": "1"},
        {"title": "character"},
    ],
)
def test_the_word_elsewhere_in_the_metadata_does_not_count(
    tmp_path: Path, metadata: dict[str, str]
) -> None:
    assert turbo_findings(tmp_path, metadata=metadata) == []


def test_no_word_no_warning_and_the_folder_does_not_count(tmp_path: Path) -> None:
    folder = tmp_path / "turbo_loras"
    folder.mkdir()
    assert turbo_findings(folder) == []


def test_the_metadata_travels_on_the_parsed_lora_as_a_read_only_mapping(tmp_path: Path) -> None:
    item = lora(tmp_path, 28, metadata={"name": "x"})
    assert item.parsed.metadata["name"] == "x"
    with pytest.raises(TypeError):
        item.parsed.metadata["name"] = "y"  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.parsed.metadata = {}  # type: ignore[misc]


def test_the_check_takes_no_separate_metadata_argument() -> None:
    assert list(inspect.signature(check_lora_on_checkpoint).parameters) == [
        "lora",
        "checkpoint",
        "weights",
    ]


def test_the_warning_comes_with_a_lora_that_is_too_large_and_with_a_turbo_checkpoint(
    tmp_path: Path,
) -> None:
    model = checkpoint(tmp_path, 28, name="turbo.safetensors")
    big = lora(tmp_path, 40, name="turbo_big.safetensors", modules="with_adaln")
    assert codes(check_lora_on_checkpoint(big, model).findings) == {
        Code.LORA_GENERATION_TOO_LARGE,
        Code.TURBO,
        Code.TURBO_LORA,
    }
    both = lora(tmp_path, 28, name="turbo_ok.safetensors", modules="with_adaln")
    assert codes(check_lora_on_checkpoint(both, model).findings) == {Code.TURBO, Code.TURBO_LORA}
