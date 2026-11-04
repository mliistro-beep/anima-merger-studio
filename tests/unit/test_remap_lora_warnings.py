"""M1.7 part A: what the user is told about the guess of the source and about the result."""

from pathlib import Path

from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, write_lora
from tests.unit.remap_helpers import identified, remap
from tests.unit.test_remap_lora_metadata import partial


def test_the_assumed_source_is_reported_as_only_the_minimum(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=40)
    result, _ = remap(lora, "b.safetensors", 52)
    assumed = [w for w in result.warnings if "smallest" in w]
    assert len(assumed) == 1
    text = assumed[0]
    assert "40 blocks" in text
    assert "source generation" in text  # what the user can do about it
    assert "to verify" in text


def test_a_given_source_is_not_second_guessed(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    result, _ = remap(lora, "b.safetensors", 52, source_blocks=40)
    assert not any("smallest" in w for w in result.warnings)


def test_a_stamped_source_is_reported_as_taken_from_the_stamp_not_as_known(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    _, middle = remap(lora, "m.safetensors", 40)
    result, _ = remap(middle, "b.safetensors", 52)
    assert not any("smallest" in w for w in result.warnings)
    assert any("Source taken from the remap stamp" in w for w in result.warnings)


def test_a_result_that_reaches_the_target_has_no_second_warning(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    result, dest = remap(lora, "b.safetensors", 52)
    assert identified(dest).generation.blocks == 52
    assert len(result.warnings) == 1  # only the assumed source


def test_a_result_that_stays_under_the_target_says_what_a_reader_will_see(tmp_path: Path) -> None:
    full = write_lora(tmp_path / "full.safetensors", blocks=28)
    low = partial(full, tmp_path / "low.safetensors", 5)
    result, dest = remap(low, "b.safetensors", 52)
    assert identified(dest).generation.blocks == 28
    text = next(w for w in result.warnings if "only touches" in w)
    assert "28 blocks" in text
    assert "52" in text
    assert "lower bound" in text


def test_a_result_between_two_generations_names_the_one_a_reader_will_see(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    result, dest = remap(lora, "b.safetensors", 52, source_blocks=40)
    assert identified(dest).generation.blocks == 40
    assert any("only touches" in w and "40 blocks" in w for w in result.warnings)


def test_a_lora_without_block_modules_is_still_remapped(tmp_path: Path) -> None:
    dims = TINY_DIMS
    names = {
        "lora_unet_final_layer_linear.lora_down.weight": ("F32", (2, dims.hidden)),
        "lora_unet_final_layer_linear.lora_up.weight": ("F32", (dims.out_channels, 2)),
    }
    lora = write_safetensors(tmp_path / "a.safetensors", names)
    result, dest = remap(lora, "b.safetensors", 40)
    assert set(identified(dest).parsed.modules[0].target.module.split(".")) == {
        "final_layer",
        "linear",
    }
    assert any("no block" in w for w in result.warnings)


def test_the_reach_warnings_carry_their_reliability_label(tmp_path: Path) -> None:
    full = write_lora(tmp_path / "full.safetensors", blocks=28)
    low = partial(full, tmp_path / "low.safetensors", 5)
    result, _ = remap(low, "b.safetensors", 52)
    assert "certain" in next(w for w in result.warnings if "only touches" in w)
    other = write_safetensors(
        tmp_path / "n.safetensors",
        {
            "lora_unet_final_layer_linear.lora_down.weight": ("F32", (2, TINY_DIMS.hidden)),
            "lora_unet_final_layer_linear.lora_up.weight": ("F32", (TINY_DIMS.out_channels, 2)),
        },
    )
    result, _ = remap(other, "o.safetensors", 40)
    assert "certain" in next(w for w in result.warnings if "no module in the main blocks" in w)
