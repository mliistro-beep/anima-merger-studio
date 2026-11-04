"""The exact advice the user reads at the end of each main finding of the safety checks."""

from pathlib import Path

from anima_merger.core.safety import (
    Code,
    Finding,
    check_checkpoints,
    check_distinct_files,
    check_lora_on_checkpoint,
    check_merge_weights,
    check_output_complete,
)
from anima_merger.core.weights import BlockWeights
from tests.unit.safety_helpers import WIDER, checkpoint, lora
from tests.unit.weights_helpers import profile_of


def one(findings: tuple[Finding, ...], code: Code) -> str:
    (found,) = [f for f in findings if f.code is code]
    return found.message


def test_checkpoint_findings(tmp_path: Path) -> None:
    a = checkpoint(tmp_path, 40, name="a.safetensors")
    small = checkpoint(tmp_path, 28, name="s.safetensors")
    wide = checkpoint(tmp_path, 40, name="w.safetensors", dims=WIDER)
    assert one(check_checkpoints([a, wide]).findings, Code.SHAPES_DIFFER).endswith(
        "Use checkpoints of the same model size: shapes that differ cannot be blended"
    )
    assert one(check_checkpoints([small, a]).findings, Code.LARGER_MODEL_NOT_A).endswith(
        "Put the larger checkpoint first, as model A"
    )
    assert one(check_checkpoints([a, small]).findings, Code.GENERATIONS_DIFFER).endswith(
        "Check a test image of the result against the originals before trusting it"
    )
    assert one(
        check_distinct_files([a.header.path, a.header.path]).findings, Code.SAME_FILE_TWICE
    ).endswith("Choose a different file for each input, or remove the repeated one")


def test_connector_and_turbo_findings(tmp_path: Path) -> None:
    v11 = checkpoint(tmp_path, 52, name="v11.safetensors", connector=True)
    plain = checkpoint(tmp_path, 52, name="turbo.safetensors")
    findings = check_checkpoints([v11, plain]).findings
    assert "Mix only models of the same kind if you can; note that it also needs" in one(
        findings, Code.CONNECTOR_MISMATCH
    )
    assert one(findings, Code.TURBO).endswith(
        "Generate with CFG 1 and 8-12 steps with this model, and compare the result with the "
        "original before trusting it"
    )
    assert one(findings, Code.TURBO_MIXED).endswith(
        "Generate a test with CFG 1 and 8-12 steps, then with the settings of the base model, "
        "and keep the originals until you are sure"
    )


def test_lora_findings(tmp_path: Path) -> None:
    model = checkpoint(tmp_path, 40)
    big = lora(tmp_path, 52, name="big.safetensors")
    assert one(
        check_lora_on_checkpoint(big, model).findings, Code.LORA_GENERATION_TOO_LARGE
    ).endswith(
        "Use a checkpoint of the 52-block generation or larger, or a LoRA made for 40 blocks "
        "or fewer"
    )
    small = lora(tmp_path, 28, text_encoder=True, metadata={"ss_network_alpha": "777"})
    weights = BlockWeights(model.model.profile).with_component("adaln", 0.5)
    findings = check_lora_on_checkpoint(small, model, weights).findings
    assert one(findings, Code.LORA_WILL_BE_REMAPPED).endswith(
        "Generate a test image with and without the LoRA before trusting the result"
    )
    assert one(findings, Code.LORA_WITHOUT_ADALN).endswith(
        "Leave the adaLN control at 1: only attention and MLP are changed"
    )
    assert one(findings, Code.LORA_HAS_TEXT_ENCODER).endswith(
        "Keep the original LoRA for the text encoder part, or use it in the program that loads "
        "the text encoder"
    )
    assert one(findings, Code.ALPHA_METADATA_DISAGREES).endswith(
        "Trust the alpha of the modules, as the other programs do; check with a test image if "
        "the strength looks wrong"
    )


def test_lora_sizes_and_output_and_weights(tmp_path: Path) -> None:
    wide = checkpoint(tmp_path, 28, dims=WIDER)
    item = lora(tmp_path, 28)
    assert one(check_lora_on_checkpoint(item, wide).findings, Code.LORA_SIZES_MISMATCH).endswith(
        "The LoRA was made for a model of another size. Use a LoRA made for the same Anima "
        "generation as the checkpoint"
    )
    model = checkpoint(tmp_path, 28, name="m.safetensors").model
    assert one(
        check_output_complete(model.profile, model, ()).findings, Code.OUTPUT_DROPS_KEYS
    ).endswith(
        "Add every tensor of the output model (copied from model A where it is not blended): "
        "without them the file may not load or may not be recognized as Anima"
    )
    weights = BlockWeights(profile_of(28)).with_global(2.0)
    assert one(check_merge_weights(weights).findings, Code.WEIGHTS_OUT_OF_RANGE).endswith(
        "Use values from 0 to 1 unless you want that on purpose"
    )
