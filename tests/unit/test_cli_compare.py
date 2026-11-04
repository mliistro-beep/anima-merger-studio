"""The `anima-merger compare` command, driven through main() on tiny synthetic checkpoints."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_compare
from anima_merger.cli import main
from tests.synthetic import write_lora
from tests.unit.analyze_helpers import write_model
from tests.unit.test_import_rules import loaded_after

LAYER1 = "blocks.5.mlp.layer1.weight"


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["compare", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    a = write_model(tmp_path / "a.safetensors")
    b = write_model(tmp_path / "b.safetensors", fill=lambda k, s: 1.5 if k == LAYER1 else 1.0)
    return a, b


def test_the_report_has_the_two_totals_the_blocks_and_the_components(
    pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, *pair)
    assert (code, err) == (0, "")
    assert "A: a.safetensors" in out and "B: b.safetensors" in out
    main_line = next(x for x in out.splitlines() if x.startswith("Main blocks"))
    assert "560 tensors" in main_line and "559 identical" in main_line and "relative" in main_line
    assert any(x.startswith("Outside the blocks") for x in out.splitlines())
    row5 = next(x for x in out.splitlines() if x.startswith("  block  5 "))
    assert "(B 5)" in row5 and "%" in row5
    assert "mlp" in out and "adaln" in out
    assert "swapped" not in out.lower()


def test_the_smaller_model_first_is_swapped_and_the_report_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    small = write_model(tmp_path / "small.safetensors", blocks=28)
    big = write_model(tmp_path / "big.safetensors", blocks=40)
    code, out, _ = run(capsys, small, big)
    assert code == 0
    assert "swapped" in out and "A: big.safetensors" in out and "B: small.safetensors" in out
    assert "(B 2)" in out  # block 3 of the 40-block model meets block 2 of the 28-block one


def test_what_was_not_compared_is_listed_with_counts_and_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_model(tmp_path / "a.safetensors", blocks=40)
    b = write_model(tmp_path / "b.safetensors", blocks=28)
    code, out, _ = run(capsys, a, b)
    assert code == 0
    text = out.replace("\n", " ")
    assert "Not compared" in out
    assert "blocks.2: 20 tensors only A has" in out
    assert "pos_embedder: 3 tensors of A that a merge copies from A as they are" in text
    assert "not blended, so they are not compared" in text
    assert "learned" not in text  # whether they were trained is not claimed


def test_the_tensors_only_b_has_are_described_by_what_a_merge_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_model(tmp_path / "a.safetensors", blocks=40)
    b = write_model(tmp_path / "b.safetensors", blocks=40)
    code, out, _ = run(capsys, a, b)
    assert code == 0
    assert "pos_embedder: 3 tensors of B that a merge does not use (not compared)" in out


def test_json_and_csv_are_written_as_new_files(
    pair: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json, out_csv = tmp_path / "c.json", tmp_path / "c.csv"
    code, out, err = run(capsys, *pair, "--json", out_json, "--csv", out_csv)
    assert (code, err) == (0, "")
    assert f"Written: {out_json}" in out and f"Written: {out_csv}" in out
    assert json.loads(out_json.read_text(encoding="utf-8"))["kind"] == "checkpoint_comparison"
    assert out_csv.read_text(encoding="utf-8").startswith("file_a,file_b,swapped,level")


def test_an_existing_destination_stops_before_any_work(
    pair: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = tmp_path / "c.csv"
    existing.write_text("keep", encoding="utf-8")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the work must not start")

    monkeypatch.setattr(cli_compare, "compare_checkpoints", boom)
    code, out, err = run(capsys, *pair, "--csv", existing)
    assert (code, out) == (1, "") and "already exists" in err
    assert "Choose another name" in err and "allow overwriting" not in err
    assert existing.read_text(encoding="utf-8") == "keep"


def test_a_lora_a_missing_file_and_nan_are_plain_errors(
    pair: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lora = write_lora(tmp_path / "lora.safetensors", blocks=28)
    code, out, err = run(capsys, lora, pair[0])
    assert (code, out) == (1, "") and "LoRA" in err
    code, _, err = run(capsys, pair[0], tmp_path / "missing.safetensors")
    assert code == 1 and "was not found" in err
    bad = write_model(
        tmp_path / "bad.safetensors", fill=lambda k, s: float("nan") if k == LAYER1 else 1.0
    )
    code, out, err = run(capsys, bad, pair[0])
    assert (code, out) == (1, "") and "NaN" in err and "anima-merger analyze" in err


def test_ctrl_c_is_exit_130_and_nothing_is_written(
    pair: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_compare, "compare_checkpoints", interrupted)
    dest = tmp_path / "c.json"
    code, out, err = run(capsys, *pair, "--json", dest)
    assert code == 130 and out == "" and "Comparison cancelled; nothing was written" in err
    assert not dest.exists()


def test_help_does_not_load_torch() -> None:
    assert "torch" not in loaded_after(
        "from anima_merger.cli import main; main(['compare', '--help'])"
    )


def test_a_finite_f64_value_past_float32_is_not_called_damage(
    pair: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wide = write_model(
        tmp_path / "wide.safetensors", dtype="F64", fill=lambda k, s: 1e300 if k == LAYER1 else 1.0
    )
    code, out, err = run(capsys, wide, pair[0])
    assert (code, out) == (1, "") and "too large" in err
    assert "damaged tensor" not in err


def test_a_count_of_one_is_written_in_the_singular(
    pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, *pair)
    assert code == 0
    assert "x_embedder: 1 tensor, 1 identical" in out and "1 tensors" not in out


def test_a_skipped_block_is_shown_with_the_block_of_b_it_meets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.synthetic import checkpoint_layout

    keys = {k[len("net.") :]: "I64" for k in checkpoint_layout(28) if k.startswith("net.blocks.5.")}
    a = write_model(tmp_path / "a.safetensors")
    b = write_model(tmp_path / "b.safetensors", dtypes=keys)
    code, out, _ = run(capsys, a, b)
    assert code == 0
    assert "  block  5 (B 5): nothing to compare" in out
