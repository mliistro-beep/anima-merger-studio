"""A LoRA of a smaller generation baked into a larger checkpoint, remapped in memory."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import manifest_between
from anima_merger.core.lora_apply import check_bake
from anima_merger.core.precision import Precision
from anima_merger.core.safety import Code, SafetyCheckFailed
from tests.unit.bake_helpers import (
    OracleLora,
    bake,
    entry,
    expected_updates,
    make_checkpoint,
    make_lora,
    request_for,
)
from tests.unit.conversion_helpers import reference_tensors
from tests.unit.remap_helpers import remap


@pytest.mark.parametrize(("lora_blocks", "ckpt_blocks"), [(28, 40), (28, 52), (40, 52)])
def test_a_smaller_lora_is_remapped_in_memory(
    tmp_path: Path, lora_blocks: int, ckpt_blocks: int
) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=ckpt_blocks)
    lora = make_lora(tmp_path, blocks=lora_blocks, alpha=2.0)
    manifest = manifest_between(lora_blocks, ckpt_blocks)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora, 0.8)], precision=Precision.FP32)
    oracle = OracleLora(lora, lora_blocks, strength=0.8, block_map=manifest.new_position)
    expected = expected_updates(ckpt, [oracle])
    for key, value in reference_tensors(out).items():
        torch.testing.assert_close(value.double(), expected[key], rtol=1e-5, atol=1e-6)
    assert result.stats.changed == lora_blocks * 10
    (text,) = [w for w in result.warnings if "remapped to" in w]
    assert f"made for {lora_blocks} blocks (a guess from its blocks: the file does not say)" in text
    assert f"remapped to {ckpt_blocks} for this bake" in text
    assert "give its real generation (source_blocks)" in text and "wrong layers" in text
    assert (
        "The mapping is certain; how well the LoRA works on the larger model is to verify" in text
    )
    assert text.index("a guess") < text.index("remapped to")


def test_the_result_equals_baking_the_file_written_by_remap(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=40)
    lora = make_lora(tmp_path, blocks=28, modules="with_adaln")
    _, remapped = remap(lora, "remapped.safetensors", 40)
    _, direct = bake(tmp_path, ckpt, [entry(ckpt, lora, 0.7)], precision=Precision.FP32)
    _, via_file = bake(
        tmp_path, ckpt, [entry(ckpt, remapped, 0.7)], name="via.safetensors",
        precision=Precision.FP32,
    )  # fmt: skip
    ours, theirs = reference_tensors(direct), reference_tensors(via_file)
    assert set(ours) == set(theirs)
    for key, value in ours.items():
        assert torch.equal(value, theirs[key])


def test_the_text_encoder_part_stays_consistent_when_remapped(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=40)
    lora = make_lora(tmp_path, blocks=28, text_encoder=True)
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora)], precision=Precision.FP32)
    assert result.stats.changed == 280
    assert result.text_encoder_left_out[0].module_count == 196


def test_an_explicit_source_generation_decides_the_mapping(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=52)
    lora = make_lora(tmp_path, blocks=28)  # looks like 28, but was made for 40
    result, out = bake(
        tmp_path, ckpt, [entry(ckpt, lora, 1.0, source_blocks=40)], precision=Precision.FP32
    )
    manifest = manifest_between(40, 52)
    expected = expected_updates(ckpt, [OracleLora(lora, 28, block_map=manifest.new_position)])
    for key, value in reference_tensors(out).items():
        torch.testing.assert_close(value.double(), expected[key], rtol=1e-5, atol=1e-6)
    (text,) = [w for w in result.warnings if "remapped to" in w]
    assert "made for 40 blocks, remapped to 52 for this bake" in text
    assert "guess" not in text and "wrong layers" not in text


def test_a_stamped_generation_is_not_called_a_guess(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=52)
    small = make_lora(tmp_path, "small.safetensors", blocks=28)
    _, stamped = remap(small, "stamped.safetensors", 40, source_blocks=28)
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, stamped)])
    (text,) = [w for w in result.warnings if "remapped to" in w]
    assert "made for 40 blocks, remapped to 52" in text
    assert "guess" not in text and "stamp" in text


def test_a_larger_lora_on_a_smaller_checkpoint_is_refused(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=28)
    lora = make_lora(tmp_path, blocks=40)
    report = check_bake(request_for(ckpt, [entry(ckpt, lora)]))
    assert Code.LORA_GENERATION_TOO_LARGE in {f.code for f in report.errors}
    with pytest.raises(SafetyCheckFailed):
        bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert not (tmp_path / "out.safetensors").exists()


def test_an_explicit_generation_larger_than_the_checkpoint_is_refused(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=40)
    lora = make_lora(tmp_path, blocks=28)
    report = check_bake(request_for(ckpt, [entry(ckpt, lora, source_blocks=52)]))
    assert Code.LORA_GENERATION_TOO_LARGE in {f.code for f in report.errors}


def test_a_lora_of_the_same_generation_is_not_remapped(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=40)
    lora = make_lora(tmp_path, blocks=40)
    report = check_bake(request_for(ckpt, [entry(ckpt, lora)]))
    assert Code.LORA_WILL_BE_REMAPPED not in {f.code for f in report.findings}
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert not any("remapped to" in text for text in result.warnings)
