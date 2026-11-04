"""A LoRA on a checkpoint: generation, sizes, adaLN, text encoder part, alpha in metadata."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.safety import Code, Reliability, check_lora_on_checkpoint
from anima_merger.core.weights import BlockWeights
from tests.unit.safety_helpers import WIDER, checkpoint, codes, lora
from tests.unit.weights_helpers import BLOCK_COUNTS, advice_smoke_check


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_a_matching_lora_with_adaln_is_clean(tmp_path: Path, blocks: int) -> None:
    model = checkpoint(tmp_path, blocks)
    item = lora(tmp_path, blocks, modules="with_adaln")
    assert check_lora_on_checkpoint(item, model).findings == ()


@pytest.mark.parametrize(("lora_blocks", "model_blocks"), [(40, 28), (52, 28), (52, 40)])
def test_a_lora_for_a_larger_generation_is_an_error(
    tmp_path: Path, lora_blocks: int, model_blocks: int
) -> None:
    model = checkpoint(tmp_path, model_blocks)
    item = lora(tmp_path, lora_blocks, modules="with_adaln")
    report = check_lora_on_checkpoint(item, model)
    (found,) = report.errors
    assert found.code is Code.LORA_GENERATION_TOO_LARGE
    assert found.reliability is Reliability.CERTAIN
    assert f"{lora_blocks} blocks" in found.message
    assert f"{model_blocks} blocks" in found.message
    assert "remapped down" in found.message
    assert advice_smoke_check(found.message)
    assert [f.code for f in report.findings] == [Code.LORA_GENERATION_TOO_LARGE]


@pytest.mark.parametrize(("lora_blocks", "model_blocks"), [(28, 40), (28, 52), (40, 52)])
def test_a_lora_for_a_smaller_generation_will_be_remapped(
    tmp_path: Path, lora_blocks: int, model_blocks: int
) -> None:
    model = checkpoint(tmp_path, model_blocks)
    item = lora(tmp_path, lora_blocks, modules="with_adaln")
    report = check_lora_on_checkpoint(item, model)
    assert report.errors == ()
    (found,) = report.warnings
    assert found.code is Code.LORA_WILL_BE_REMAPPED
    assert found.reliability is Reliability.TO_VERIFY
    assert f"{lora_blocks} blocks" in found.message
    assert f"{model_blocks} blocks" in found.message
    assert "Semantic Connector" not in found.message
    assert advice_smoke_check(found.message)


def test_a_remap_onto_the_connector_model_names_the_v11_doubt(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 52, connector=True)
    item = lora(tmp_path, 28, modules="with_adaln")
    (found,) = check_lora_on_checkpoint(item, model).warnings
    assert found.code is Code.LORA_WILL_BE_REMAPPED
    assert "v1.1" in found.message
    assert "to verify" in found.message


def test_a_lora_without_adaln_gives_no_finding_when_no_weights_are_given(
    tmp_path: Path,
) -> None:
    model = checkpoint(tmp_path, 28)
    assert check_lora_on_checkpoint(lora(tmp_path, 28), model).findings == ()


def test_a_lora_without_adaln_warns_only_for_a_non_default_adaln_factor(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28)
    item = lora(tmp_path, 28)
    neutral = BlockWeights(model.model.profile).with_block(3, 0.5)
    assert check_lora_on_checkpoint(item, model, neutral).findings == ()
    assert (
        check_lora_on_checkpoint(item, model, neutral.with_component("adaln", 1.0)).findings == ()
    )
    report = check_lora_on_checkpoint(item, model, neutral.with_component("adaln", 0.5))
    (found,) = report.warnings
    assert found.code is Code.LORA_WITHOUT_ADALN
    assert found.reliability is Reliability.CERTAIN
    assert "adaLN factor 0.5" in found.message


def test_a_lora_with_adaln_never_warns_about_the_factor(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28)
    item = lora(tmp_path, 28, modules="with_adaln")
    weights = BlockWeights(model.model.profile).with_component("adaln", 0.5)
    assert check_lora_on_checkpoint(item, model, weights).findings == ()


def test_a_lora_with_no_dit_module_does_not_warn_about_adaln(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28)
    full = lora(tmp_path, 28, text_encoder=True)
    item = replace(full, parsed=replace(full.parsed, modules=()))
    weights = BlockWeights(model.model.profile).with_component("adaln", 0.5)
    assert Code.LORA_WITHOUT_ADALN not in codes(
        check_lora_on_checkpoint(item, model, weights).findings
    )


def test_a_turbo_checkpoint_adds_the_turbo_finding_to_a_lora_check(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28, name="turbo.safetensors")
    item = lora(tmp_path, 28, modules="with_adaln")
    assert codes(check_lora_on_checkpoint(item, model).findings) == {Code.TURBO}
    too_large = lora(tmp_path, 40, name="big.safetensors", modules="with_adaln")
    assert codes(check_lora_on_checkpoint(too_large, model).findings) == {
        Code.LORA_GENERATION_TOO_LARGE,
        Code.TURBO,
    }


def test_a_lora_with_a_text_encoder_part_warns_that_it_does_not_go_into_the_dit(
    tmp_path: Path,
) -> None:
    model = checkpoint(tmp_path, 28)
    item = lora(tmp_path, 28, modules="with_adaln", text_encoder=True)
    (found,) = check_lora_on_checkpoint(item, model).warnings
    assert found.code is Code.LORA_HAS_TEXT_ENCODER
    assert "text encoder" in found.message
    assert "DiT" in found.message
    assert advice_smoke_check(found.message)


def test_a_disagreeing_metadata_alpha_warns(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28)
    item = lora(tmp_path, 28, modules="with_adaln", metadata={"ss_network_alpha": "777"})
    (found,) = check_lora_on_checkpoint(item, model).warnings
    assert found.code is Code.ALPHA_METADATA_DISAGREES
    assert "777" in found.message
    assert "ss_network_alpha" in found.message
    assert advice_smoke_check(found.message)


def test_a_lora_made_for_other_sizes_is_an_error_that_names_them(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 28, dims=WIDER)
    item = lora(tmp_path, 28, modules="with_adaln")
    report = check_lora_on_checkpoint(item, model)
    (found,) = report.errors
    assert found.code is Code.LORA_SIZES_MISMATCH
    assert "hidden width" in found.message
    assert "8" in found.message and "16" in found.message
    assert advice_smoke_check(found.message)
    with pytest.raises(Exception, match="hidden width"):
        report.raise_if_errors()


def test_several_findings_come_together_without_raising(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 52, connector=True)
    item = lora(tmp_path, 28, text_encoder=True, metadata={"ss_network_alpha": "777"})
    weights = BlockWeights(model.model.profile).with_component("adaln", 0.5)
    assert codes(check_lora_on_checkpoint(item, model, weights).findings) == {
        Code.LORA_WILL_BE_REMAPPED,
        Code.LORA_WITHOUT_ADALN,
        Code.LORA_HAS_TEXT_ENCODER,
        Code.ALPHA_METADATA_DISAGREES,
    }


def test_a_lora_with_only_a_text_encoder_part_says_it_has_nothing_for_the_dit(
    tmp_path: Path,
) -> None:
    model = checkpoint(tmp_path, 28)
    item = lora(tmp_path, 28, text_encoder=True)
    item = replace(item, parsed=replace(item.parsed, modules=()))  # no DiT module at all
    report = check_lora_on_checkpoint(item, model)
    (found,) = report.warnings
    assert "no module for the DiT" in found.message


def test_no_message_has_a_double_period(tmp_path: Path) -> None:
    connector = checkpoint(tmp_path, 52, connector=True)
    plain = checkpoint(tmp_path, 40, name="plain.safetensors")
    with_te = lora(tmp_path, 28, text_encoder=True, metadata={"ss_network_alpha": "777"})
    te_only = replace(with_te, parsed=replace(with_te.parsed, modules=()))
    messages = [
        f.message
        for item, model in ((with_te, connector), (with_te, plain), (te_only, plain))
        for f in check_lora_on_checkpoint(item, model).findings
    ]
    assert len(messages) >= 6
    assert not [m for m in messages if ".." in m]
