"""What the command does with a LoRA that has only a text encoder part, which the Resize LoRA
page follows (it does not guess): a fixed rank works, and leaving the part out leaves nothing."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.inspect import inspect_file
from anima_merger.viewmodel.lora_resize_form import LoraResizeForm
from anima_merger.viewmodel.lora_resize_validation import validate_form
from anima_merger.viewmodel.model_summary import file_facts
from tests.unit.lora_analysis_helpers import EXTRAS, add_module
from tests.unit.lora_helpers import header_from, lora_shapes


@pytest.fixture
def te_only(tmp_path: Path) -> Path:
    shapes = {k: v for k, v in lora_shapes(28, text_encoder=True).items() if "lora_te_" in k}
    return header_from(tmp_path / "te.safetensors", shapes).path


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str]:
    code = main(["lora-resize", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def test_a_fixed_rank_resizes_it_as_the_base_generation(
    tmp_path: Path, te_only: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, text = run(capsys, te_only, "--out", tmp_path / "o.safetensors", "--rank", "2", "--check")

    assert code == 0 and "Check passed" in text and "28 blocks" in text


def test_a_rule_with_a_rank_resizes_it_too(
    tmp_path: Path, te_only: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ("--out", tmp_path / "o.safetensors", "--rank", "8", "--rank-method", "sv_fro")

    code, text = run(capsys, te_only, *args, "--rank-param", "0.9", "--check")

    assert code == 0 and "Check passed" in text


def test_leaving_the_text_encoder_part_out_leaves_nothing_to_write(
    tmp_path: Path, te_only: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "o.safetensors"

    code, text = run(capsys, te_only, "--out", out, "--rank", "2", "--no-te", "--check")

    assert code != 0 and "no module is left to write" in text and not out.exists()


def test_peft_cannot_hold_it(
    tmp_path: Path, te_only: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, text = run(
        capsys, te_only, "--out", tmp_path / "o.safetensors", "--rank", "2", "--format", "peft"
    )

    assert code != 0 and "PEFT format has no text encoder part" in text


def test_a_rule_without_a_rank_and_without_the_text_encoder_part_is_a_clear_error(
    tmp_path: Path, te_only: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "o.safetensors"
    args = ("--out", out, "--rank-method", "sv_fro", "--rank-param", "0.9", "--no-te")

    code, text = run(capsys, te_only, *args, "--check")

    assert code == 1 and not out.exists()
    assert "Traceback" not in text and "max()" not in text
    assert "only a text encoder part" in text and "Remove --no-te" in text


@pytest.fixture
def te_and_extra(tmp_path: Path) -> Path:
    """A text encoder part and a transformer module outside the blocks: no block, so the
    block count is None, but the transformer part is not empty."""
    shapes = {k: v for k, v in lora_shapes(28, text_encoder=True).items() if "lora_te_" in k}
    out_dim, in_dim = EXTRAS["final_layer.linear"]
    add_module(shapes, "final_layer.linear", out_dim, in_dim)
    return header_from(tmp_path / "te_extra.safetensors", shapes).path


def problems_of(path: Path, out: Path) -> list[str]:
    facts = file_facts(inspect_file(str(path)))
    assert facts is not None
    form = LoraResizeForm(lora=str(path), rank="2", no_te=True, out=str(out))
    return [problem.field for problem in validate_form(form, 28, facts)]


def test_the_facts_count_the_modules_of_the_transformer(te_only: Path, te_and_extra: Path) -> None:
    only = file_facts(inspect_file(str(te_only)))
    extra = file_facts(inspect_file(str(te_and_extra)))

    assert only is not None and extra is not None
    assert (only.block_count, only.dit_modules, only.has_text_encoder) == (None, 0, True)
    assert (extra.block_count, extra.dit_modules, extra.has_text_encoder) == (None, 1, True)


def test_the_form_follows_the_core_on_leaving_the_text_encoder_part_out(
    tmp_path: Path, te_only: Path, te_and_extra: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "o.safetensors"

    only_code, _ = run(capsys, te_only, "--out", out, "--rank", "2", "--no-te", "--check")
    extra_code, extra_text = run(
        capsys, te_and_extra, "--out", out, "--rank", "2", "--no-te", "--check"
    )

    assert only_code != 0 and problems_of(te_only, out) == ["no-te"]
    assert extra_code == 0 and "Check passed" in extra_text
    assert problems_of(te_and_extra, out) == []
