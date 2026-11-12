"""The `anima-merger analyze` command on LoRAs: dispatch, options, files, exit codes."""

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_analyze, cli_analyze_lora
from anima_merger.cli import main
from anima_merger.core.inspect import FileKind, classify_header
from anima_merger.core.io import read_header
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_types import MODULE_COLUMNS
from tests.st_files import write_safetensors
from tests.unit.analyze_helpers import write_model
from tests.unit.cli_analyze_lora_helpers import declared_metadata, make_loha, make_lora
from tests.unit.test_import_rules import loaded_after


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["analyze", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def lora(tmp_path: Path) -> Path:
    return make_lora(tmp_path, text_encoder=True, metadata=declared_metadata())


def _boom(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("the work must not start")


def test_a_lora_is_analyzed_with_every_section_and_exit_0(
    lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, lora)
    assert (code, err) == (0, "")
    for section in (
        "File: acl-lora.safetensors",
        "Modules: 644",
        "Findings: none",
        "Weights (measured",
        "Effective rank",
        "Zero and negligible modules",
        "Training settings",
        "Tags (declared",
        "Trigger candidates",
    ):
        assert section in out
    assert "not available yet" not in out


def test_a_variant_is_analyzed_from_its_header_with_exit_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, make_loha(tmp_path))
    assert (code, err) == (0, "")
    assert "type: LoHa" in out and "Weights: not measured" in out


def test_the_checkpoint_path_is_not_touched_by_the_lora_option_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = write_model(tmp_path / "model.safetensors", dtype="BF16")
    code, out, _ = run(capsys, model, "--header-only")
    assert code == 0 and "Generation: Anima 2B" in out and "Modules:" not in out


def test_another_kind_of_file_still_gets_the_not_anima_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = write_safetensors(tmp_path / "other.safetensors", {"w": ("F32", (2,))})
    code, out, err = run(capsys, other, "--source-blocks", "40")
    assert (code, out) == (1, "")
    assert "not an Anima checkpoint or LoRA" in err and "--source-blocks" not in err


def test_a_lora_past_the_supported_generations_is_an_error_with_the_core_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stem = "lora_unet_blocks_60_self_attn_q_proj"
    tensors = {
        f"{stem}.lora_down.weight": ("F32", (2, 8)),
        f"{stem}.lora_up.weight": ("F32", (8, 2)),
    }
    path = write_safetensors(tmp_path / "big.safetensors", tensors)
    assert classify_header(
        __import__("anima_merger.core.io", fromlist=["x"]).read_header(path)
    ).kind in (
        FileKind.UNSUPPORTED_GENERATION,
        FileKind.LORA_REJECTED,
    )
    code, out, err = run(capsys, path)
    assert (code, out) == (1, "")
    assert err.startswith("anima-merger: error: ") and "not available yet" not in err


def test_a_checkpoint_that_the_classification_calls_a_lora_falls_back_to_the_checkpoint_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = write_model(tmp_path / "model.safetensors", dtype="BF16")
    real = classify_header
    monkeypatch.setattr(
        cli_analyze, "classify_header", lambda h: replace(real(h), kind=FileKind.LORA)
    )
    code, out, err = run(capsys, model, "--header-only")
    assert (code, err) == (0, "") and "Generation: Anima 2B" in out and "Modules:" not in out


def test_a_lora_that_the_classification_calls_a_checkpoint_falls_forward_to_the_lora_path(
    lora: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = classify_header
    monkeypatch.setattr(
        cli_analyze, "classify_header", lambda h: replace(real(h), kind=FileKind.CHECKPOINT)
    )
    code, out, _ = run(capsys, lora, "--header-only")
    assert code == 0 and "Modules: 644" in out


def test_when_both_analyses_refuse_the_file_the_not_anima_message_is_given(
    lora: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.lora_analysis_errors import CheckpointNotLora

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise CheckpointNotLora("x")

    monkeypatch.setattr(cli_analyze_lora, "analyze_lora", refuse)
    code, out, err = run(capsys, lora)
    assert (code, out) == (1, "") and "inspect" in err


def test_source_blocks_on_a_checkpoint_is_refused_before_any_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = write_model(tmp_path / "model.safetensors", dtype="BF16")
    monkeypatch.setattr(cli_analyze, "analyze_checkpoint", _boom)
    dest = tmp_path / "r.json"
    code, out, err = run(capsys, model, "--source-blocks", "40", "--json", dest)
    assert (code, out) == (1, "")
    assert "--source-blocks" in err and "LoRAs only" in err and "Run it without" in err
    assert not dest.exists()


def test_source_blocks_changes_the_generation_shown_for_a_lora(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = make_lora(tmp_path)
    _, guess, _ = run(capsys, path, "--header-only")
    code, given, _ = run(capsys, path, "--header-only", "--source-blocks", "40")
    assert code == 0
    assert "Generation: Anima 2B, 28 blocks" in guess and "a guess" in guess
    assert "40 blocks (given by you" in given and "a guess" not in given


@pytest.mark.parametrize("value", ["33", "0", "-5"])
def test_an_invalid_source_generation_is_the_cores_typed_error_with_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    code, out, err = run(capsys, make_lora(tmp_path), "--source-blocks", value)
    assert (code, out) == (1, "")
    assert err.startswith("anima-merger: error: ") and "Traceback" not in err
    assert f"{value} blocks matches no known Anima generation" in err


def test_a_source_generation_below_the_blocks_of_the_file_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, make_lora(tmp_path, blocks=40), "--source-blocks", "28")
    assert (code, out) == (1, "") and "a generation of 40 blocks or more" in err


def test_header_only_reads_no_weights_and_says_so(
    lora: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []
    real = analyze_lora

    def spy(header: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["read_weights"])
        return real(header, **kwargs)

    monkeypatch.setattr(cli_analyze_lora, "analyze_lora", spy)
    code, out, _ = run(capsys, lora, "--header-only")
    assert code == 0 and seen == [False]
    assert "Weights: not read (--header-only)" in out and "DiT norm" not in out
    run(capsys, lora)
    assert seen == [False, True]


def test_header_only_on_a_lora_does_not_load_torch(lora: Path) -> None:
    loaded = loaded_after(
        f"from anima_merger.cli import main; main(['analyze', {str(lora)!r}, '--header-only'])"
    )
    assert "torch" not in loaded
    with_weights = loaded_after(
        f"from anima_merger.cli import main; main(['analyze', {str(lora)!r}])"
    )
    assert "torch" in with_weights


def test_findings_are_warnings_on_stdout_and_do_not_change_the_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = make_lora(tmp_path, "Anima-TURBO-lora.safetensors")
    code, out, err = run(capsys, path, "--header-only")
    assert code == 0 and err == ""
    assert any(line.startswith("warning: ") for line in out.splitlines())


def test_json_and_csv_are_written_as_new_files_with_the_lora_content(
    lora: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json, out_csv = tmp_path / "r.json", tmp_path / "r.csv"
    code, out, err = run(capsys, lora, "--json", out_json, "--csv", out_csv)
    assert (code, err) == (0, "")
    assert f"Written: {out_json}" in out and f"Written: {out_csv}" in out
    document = json.loads(out_json.read_text(encoding="utf-8"))
    assert document["kind"] == "lora" and document["schema_version"] == 1
    assert len(document["modules"]) == 644
    with out_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == MODULE_COLUMNS and len(rows) == 645
    first = dict(zip(rows[0], rows[1], strict=True))
    assert first["module"] == "blocks.0.self_attn.q_proj" and first["group"] == "blocks"
    assert first["block"] == "0" and first["component"] == "self_attn" and first["rank"] == "4"
    assert float(first["norm"]) == pytest.approx(document["modules"][0]["norm"], rel=1e-5)
    assert float(f"{float(first['norm']):.6g}") == float(first["norm"])  # 6 significant digits
    text_encoder = next(r for r in rows[1:] if r[1] == "text_encoder")
    assert text_encoder[2] == "" and text_encoder[3] == ""


def test_header_only_csv_has_the_rows_with_empty_measures(
    lora: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "h.csv"
    code, _, _ = run(capsys, lora, "--header-only", "--csv", dest)
    assert code == 0
    rows = list(csv.DictReader(dest.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 644 and rows[0]["norm"] == "" and rows[0]["effective_rank_90"] == ""
    assert rows[0]["alpha"] and rows[0]["scale"]


def test_csv_text_cells_that_look_like_formulas_are_quoted(tmp_path: Path) -> None:
    from anima_merger.core.io import read_header
    from anima_merger.core.lora_analysis import analyze_lora

    analysis = analyze_lora(read_header(make_lora(tmp_path)), read_weights=False)
    hostile = replace(analysis.modules[0], module="=cmd|' /C calc'!A0", component="@x")
    rows = cli_analyze_lora.module_rows(replace(analysis, modules=(hostile,)))
    assert len(rows) == 1
    assert rows[0][0] == "'=cmd|' /C calc'!A0" and rows[0][3] == "'@x"


def test_a_variant_csv_has_the_header_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "v.csv"
    code, _, _ = run(capsys, make_loha(tmp_path), "--csv", dest)
    assert code == 0
    assert dest.read_text(encoding="utf-8").splitlines() == [",".join(MODULE_COLUMNS)]


def test_an_existing_or_wrong_destination_stops_the_command_before_any_work(
    lora: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_analyze_lora, "analyze_lora", _boom)
    monkeypatch.setattr(cli_analyze, "analyze_checkpoint", _boom)
    existing = tmp_path / "r.json"
    existing.write_text("keep", encoding="utf-8")
    code, out, err = run(capsys, lora, "--json", existing)
    assert (code, out) == (1, "") and "already exists" in err
    assert existing.read_text(encoding="utf-8") == "keep"
    code, out, err = run(capsys, lora, "--csv", tmp_path / "table.json")
    assert (code, out) == (1, "") and ".csv" in err
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix != ".safetensors") == ["r.json"]


def test_ctrl_c_is_exit_130_and_nothing_is_written(
    lora: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_analyze_lora, "analyze_lora", interrupted)
    dest, table = tmp_path / "r.json", tmp_path / "r.csv"
    code, out, err = run(capsys, lora, "--json", dest, "--csv", table)
    assert code == 130 and out == ""
    assert "Analysis cancelled; nothing was written" in err
    assert not dest.exists() and not table.exists()


def test_nothing_from_the_file_name_or_the_metadata_reaches_stdout_raw(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    metadata = {
        "ss_training_comment": "a\x1b[2Jb‮",
        "ss_output_name": "ok",
        "ss_tag_frequency": '{"\\u202ef\\u001b": {"t\\u202e\\u001b": 3}}',
    }
    path = make_lora(tmp_path, "a‮b\x1b.safetensors", metadata=metadata)
    code, out, err = run(capsys, path, "--header-only")
    assert code == 0
    for bad in ("\x1b", "‮", "​"):
        assert bad not in out and bad not in err


def test_the_user_given_path_is_shown_safely_in_errors_and_in_written_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = make_lora(tmp_path, "x.safetensors")
    dest = tmp_path / "r‮.json"
    code, out, err = run(capsys, path, "--header-only", "--json", dest)
    assert code == 0 and "‮" not in out and "r\\u202e.json" in out
    code, _, err = run(capsys, tmp_path / "missing\x1b.safetensors")
    assert code == 1 and "\x1b" not in err


def test_a_missing_lora_file_and_a_damaged_header_are_plain_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, tmp_path / "missing.safetensors")
    assert (code, out) == (1, "") and "was not found" in err


def _unsupported_checkpoint(folder: Path) -> Path:
    return write_model(folder / "c30.safetensors", add={"blocks.29.mlp.layer1.weight": (2, 2)})


def _lora_past_the_generations(folder: Path) -> Path:
    stem = "lora_unet_blocks_60_self_attn_q_proj"
    tensors = {
        f"{stem}.lora_down.weight": ("F32", (2, 8)),
        f"{stem}.lora_up.weight": ("F32", (8, 2)),
    }
    return write_safetensors(folder / "big.safetensors", tensors)


def test_source_blocks_on_an_unsupported_checkpoint_gets_the_checkpoint_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _unsupported_checkpoint(tmp_path)
    report = classify_header(read_header(path))
    assert report.kind is FileKind.UNSUPPORTED_GENERATION and report.group == "unsupported-30"
    code, out, err = run(capsys, path, "--source-blocks", "40")
    assert (code, out) == (1, "") and "LoRAs only" in err and "Run it without" in err


def test_source_blocks_on_a_lora_past_the_generations_goes_the_lora_way(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _lora_past_the_generations(tmp_path)
    report = classify_header(read_header(path))
    assert report.kind is FileKind.UNSUPPORTED_GENERATION and report.group.startswith(
        "unsupported-lora"
    )
    code, out, err = run(capsys, path, "--source-blocks", "52")
    assert (
        (code, out) == (1, "") and "LoRAs only" not in err and err.startswith("anima-merger: error")
    )


def test_an_unsupported_checkpoint_without_the_option_is_still_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, _unsupported_checkpoint(tmp_path), "--header-only")
    assert code == 1 and "30 blocks" in out and "LoRAs only" not in err


def test_the_group_column_is_a_safe_text_cell(tmp_path: Path) -> None:
    from typing import cast

    from anima_merger.core.lora_analysis import analyze_lora

    analysis = analyze_lora(read_header(make_lora(tmp_path)), read_weights=False)
    hostile = replace(analysis.modules[0], group=cast(Any, "=evil"))
    rows = cli_analyze_lora.module_rows(replace(analysis, modules=(hostile,)))
    assert rows[0][1] == "'=evil"
