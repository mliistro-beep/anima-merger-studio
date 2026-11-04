"""Turbo detection: only the word in the file name or the metadata, with the limits told."""

from pathlib import Path

import pytest

from anima_merger.core.safety import Code, Reliability, check_checkpoints
from anima_merger.core.safety_turbo import find_turbo
from tests.unit.safety_helpers import checkpoint, codes
from tests.unit.weights_helpers import advice_smoke_check


@pytest.mark.parametrize(
    "name", ["anima_turbo.safetensors", "Anima-TURBO-v1.safetensors", "turboAnima.safetensors"]
)
def test_the_word_in_the_file_name_is_found_in_any_case(tmp_path: Path, name: str) -> None:
    model = checkpoint(tmp_path, 28, name=name)
    sign = find_turbo(model)
    assert sign is not None and sign.source == "file name" and sign.key is None
    (found,) = check_checkpoints([model]).warnings
    assert found.code is Code.TURBO
    assert found.reliability is Reliability.PROBABLE
    assert "file name" in found.message


@pytest.mark.parametrize(
    "metadata",
    [{"modelspec.title": "Anima Turbo 1"}, {"description": "TURBO"}, {"my_turbo_flag": "1"}],
)
def test_the_word_in_the_metadata_is_found(tmp_path: Path, metadata: dict[str, str]) -> None:
    model = checkpoint(tmp_path, 28, metadata=metadata)
    sign = find_turbo(model)
    assert sign is not None and sign.source == "metadata"
    assert sign.key == next(iter(metadata))
    (found,) = check_checkpoints([model]).warnings
    assert found.code is Code.TURBO
    assert f"metadata key {next(iter(metadata))!r}" in found.message


def test_the_message_tells_how_to_generate_and_the_limit_of_the_detection(
    tmp_path: Path,
) -> None:
    model = checkpoint(tmp_path, 28, name="turbo.safetensors")
    (found,) = check_checkpoints([model]).warnings
    for text in ("CFG 1", "8-12 steps", "renamed", "same keys"):
        assert text in found.message
    assert advice_smoke_check(found.message)


def test_no_word_no_warning_and_the_folder_does_not_count(tmp_path: Path) -> None:
    folder = tmp_path / "turbo_models"
    folder.mkdir()
    model = checkpoint(folder, 28, name="anima.safetensors", metadata={"title": "Anima base"})
    assert find_turbo(model) is None
    assert check_checkpoints([model]).findings == ()


def test_the_metadata_text_is_not_echoed(tmp_path: Path) -> None:
    secret = "turbo " + "Z" * 5000
    model = checkpoint(tmp_path, 28, metadata={"description": secret})
    (found,) = check_checkpoints([model]).warnings
    assert "ZZZZ" not in found.message


def test_a_turbo_mixed_with_a_model_that_is_not_flagged_warns_twice(tmp_path: Path) -> None:
    turbo = checkpoint(tmp_path, 28, name="turbo.safetensors")
    base = checkpoint(tmp_path, 28, name="base.safetensors")
    for models in ([turbo, base], [base, turbo]):
        report = check_checkpoints(models)
        assert report.errors == ()
        assert codes(report.findings) == {Code.TURBO, Code.TURBO_MIXED}
        mixed = next(f for f in report.findings if f.code is Code.TURBO_MIXED)
        assert mixed.reliability is Reliability.PROBABLE
        assert "base.safetensors" in mixed.message
        assert "CFG 1" in mixed.message
        assert "renamed" in mixed.message
        assert advice_smoke_check(mixed.message)


def test_two_turbo_models_each_warn_but_are_not_mixed(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 28, name="turbo_a.safetensors")
    two = checkpoint(tmp_path, 28, name="b.safetensors", metadata={"title": "Turbo"})
    report = check_checkpoints([one, two])
    assert [f.code for f in report.findings] == [Code.TURBO, Code.TURBO]


def test_the_message_says_where_in_the_metadata_and_that_a_mix_may_carry_it(
    tmp_path: Path,
) -> None:
    model = checkpoint(tmp_path, 28, metadata={"modelspec.title": "Anima Turbo 1"})
    (found,) = check_checkpoints([model]).warnings
    assert "value of the metadata key 'modelspec.title'" in found.message
    assert "mix of Turbo and other models" in found.message
    assert "this looks like a Turbo model" not in found.message
    keyed = checkpoint(tmp_path, 28, name="b.safetensors", metadata={"my_turbo_flag": "1"})
    (key_found,) = check_checkpoints([keyed]).warnings
    assert "in the metadata key 'my_turbo_flag'" in key_found.message
    named = checkpoint(tmp_path, 28, name="turbo.safetensors")
    (name_found,) = check_checkpoints([named]).warnings
    assert "mix of Turbo" not in name_found.message


def test_a_huge_metadata_key_is_shortened_in_the_message(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28, metadata={"turbo" + "k" * 5000: "1"})
    (found,) = check_checkpoints([model]).warnings
    assert (
        "kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk"
        not in found.message
    )
