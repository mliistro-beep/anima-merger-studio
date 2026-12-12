"""What the Preview page checks in Blocks mode before Check and Start."""

from pathlib import Path

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.preview_blocks_form import BlocksForm
from anima_merger.viewmodel.preview_blocks_validation import validate_blocks
from anima_merger.viewmodel.preview_form import PreviewForm
from tests.unit.bake_helpers import make_checkpoint, make_lora


def test_a_good_analysis_has_no_problem(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, "base.safetensors")
    lora = make_lora(tmp_path, "a.safetensors")
    base = PreviewForm(
        checkpoint=str(checkpoint), prompt="x", loras=(BakeLoraRow(str(lora)),), out="/x/a.png"
    )

    assert validate_blocks(base, BlocksForm(), 28, (28,)) == ()


def test_the_problems_of_the_base_come_before_those_of_the_analysis() -> None:
    problems = validate_blocks(PreviewForm(), BlocksForm(), None, ())

    assert problems[0].field == "checkpoint" and problems[-1].field == "blocks-lora"
