"""The text and the CSV rows of `extract`, built from real results on tiny synthetic pairs."""

from pathlib import Path

import pytest

from anima_merger.cli_extract_format import (
    CSV_COLUMNS,
    check_lines,
    check_summary,
    csv_rows,
    result_lines,
    understood_lines,
)
from anima_merger.core.lora_extract import check_lora_extract
from anima_merger.core.lora_extract_plan import build_extract_plan, prepare_extract
from anima_merger.core.lora_extract_request import ExtractGroup
from anima_merger.core.lora_extract_result import ExtractedModule
from anima_merger.core.lora_rank_rules import RankMethod
from anima_merger.core.precision import Precision
from tests.unit.lora_extract_helpers import (
    extract,
    fixed,
    full_rank,
    make_base,
    pair,
    request_for,
    rule,
    with_connector,
)


def some_identical(key: str, shape: tuple[int, ...], index: int):  # type: ignore[no-untyped-def]
    return None if index % 4 == 0 else full_rank(shape, seed=100 + index)


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    return pair(tmp_path, delta=some_identical)


def test_the_columns_are_fixed() -> None:
    assert CSV_COLUMNS == (
        "module", "group", "block", "rank", "energy_kept", "relative_change"
    )  # fmt: skip


def test_a_row_per_module_with_group_block_and_numbers_rounded(
    tmp_path: Path, files: tuple[Path, Path]
) -> None:
    result, _ = extract(tmp_path, *files, fixed(2), hash_sources=False)
    rows = csv_rows(result.modules)
    assert len(rows) == result.summary.extracted
    first, item = rows[0], result.modules[0]
    assert first[:4] == [item.module, "attn_mlp", "0", "2"]
    assert first[4] == repr(float(f"{item.energy_share:.6g}"))
    assert first[5] == repr(float(f"{item.change:.6g}"))
    assert all(len(row[5].replace("0.", "").replace(".", "")) <= 12 for row in rows)


def test_a_module_outside_the_blocks_has_an_empty_block_and_unknown_numbers_are_empty() -> None:
    modules = [
        ExtractedModule("llm_adapter.blocks.0.q", ExtractGroup.LLM_ADAPTER, None, 4),
        ExtractedModule("=cmd", ExtractGroup.ADALN, 3, 4),
    ]
    assert csv_rows(modules) == [
        ["llm_adapter.blocks.0.q", "llm_adapter", "", "4", "", ""],
        ["'=cmd", "adaln", "3", "4", "", ""],
    ]


def test_the_check_summary_says_what_was_not_created() -> None:
    assert check_summary(0, 1) == "Check passed: 0 errors and 1 warning. Nothing was created."
    failed = check_summary(2, 0)
    assert failed.startswith("Check failed: 2 errors and 0 warnings.")
    assert "would not start" in failed and "Nothing was created" in failed


def test_the_echo_shows_every_value_in_words(tmp_path: Path, files: tuple[Path, Path]) -> None:
    request = request_for(*files, fixed(8), include=frozenset(ExtractGroup), hash_sources=False)
    plan = build_extract_plan(request, prepare_extract(request))
    dest = tmp_path / "o.safetensors"
    lines = understood_lines(request, plan, dest, rank_given=True)
    text = "\n".join(lines)
    assert lines and lines[0].startswith("Extract: ")
    assert "  Base (A): base.safetensors  28 blocks, prefix net., no variant" in text
    assert "  Tuned (B): tuned.safetensors  28 blocks" in text
    assert "tuned minus base" in text and "opposite" in text
    assert "  Groups: attention and MLP, adaLN, llm_adapter" in text
    assert "  Rule: fixed rank 8" in text
    assert "  Format: kohya" in text
    assert "  Precision: fp32 (the widest stored type of the tuned model)" in text
    assert "  Hash of the checkpoints: no (--no-hash)" in text
    assert f"  Output: {dest}" in text
    assert "reads both checkpoints whole" in text
    assert "about 2 minutes on CPU for two 4 GB checkpoints at rank 32, hashes included" in text
    assert "probabile" in text and "hashing reads them once more" in text


def test_the_echo_says_when_the_precision_or_the_groups_are_as_asked(
    tmp_path: Path, files: tuple[Path, Path]
) -> None:
    asked = request_for(*files, rule(RankMethod.SV_FRO, 0.9, 16), precision=Precision.BF16)
    plan = build_extract_plan(asked, prepare_extract(asked))
    text = "\n".join(understood_lines(asked, plan, tmp_path / "o.safetensors", rank_given=True))
    assert "  Precision: bf16 (as you said)" in text
    assert "  Groups: attention and MLP\n" in text + "\n"
    assert "  Rule: sv_fro 0.9, at most 16 per module" in text
    assert "  Hash of the checkpoints: yes" in text


def test_the_rule_line_says_when_the_maximum_is_the_default(
    tmp_path: Path, files: tuple[Path, Path]
) -> None:
    asked = request_for(*files, rule(RankMethod.SV_FRO, 0.9, 32))
    plan = build_extract_plan(asked, prepare_extract(asked))
    dest = tmp_path / "o.safetensors"
    note = "(the default; raise it with --rank, for example --rank 128)"
    assert f"  Rule: sv_fro 0.9, at most 32 per module {note}" in understood_lines(
        asked, plan, dest, rank_given=False
    )
    assert "  Rule: sv_fro 0.9, at most 32 per module" in understood_lines(
        asked, plan, dest, rank_given=True
    )
    assert not [ln for ln in understood_lines(asked, plan, dest, rank_given=True) if note in ln]


def test_the_echo_names_the_variant_of_each_checkpoint(tmp_path: Path) -> None:
    plain = make_base(tmp_path, "plain.safetensors", blocks=52, seed=3)
    connector = with_connector(plain, tmp_path / "connector.safetensors")
    request = request_for(plain, connector, fixed(4))
    plan = build_extract_plan(request, prepare_extract(request))
    text = "\n".join(understood_lines(request, plan, tmp_path / "o.safetensors", rank_given=True))
    assert "  Base (A): plain.safetensors  52 blocks, prefix net., no variant" in text
    assert (
        "  Tuned (B): connector.safetensors  52 blocks, prefix net., variant Semantic "
        "Connector (Anima-3.8B v1.1)"
    ) in text


def test_the_check_without_a_scan_says_what_it_does_not_know(files: tuple[Path, Path]) -> None:
    check = check_lora_extract(request_for(*files, fixed(4)), scan=False)
    lines = check_lines(check)
    text = "\n".join(lines)
    assert "Candidate modules: 280" in text
    assert "Ranks: min 4, median 4, max 4" in text
    assert "Size of the LoRA: at most about " in text
    assert "No weight was read" in text and "identical" in text and "energy" in text
    assert "Energy kept" not in text


def test_the_result_reports_counts_ranks_size_energy_and_blocks(
    tmp_path: Path, files: tuple[Path, Path]
) -> None:
    result, dest = extract(tmp_path, *files, fixed(1), hash_sources=False)
    lines = result_lines(result, dest.stat().st_size, warned=True)
    text = "\n".join(lines)
    assert lines and lines[0].startswith(f"Written: {dest} (")
    summary = result.summary
    assert (
        f"Modules: {summary.extracted} extracted of {summary.candidates} candidates; "
        f"{summary.identical} identical in the two checkpoints, left out"
    ) in text
    assert summary.identical > 0
    assert "Ranks: min 1, median 1, max 1" in text
    assert "Size: " in text
    assert "Energy kept: " in text and "% overall" in text and "certo" in text
    assert "da verificare su Anima" in text
    assert "the recipe does not record the energy" in text
    weakest = text.split("Modules that keep the least energy:")[1].split("Blocks")[0]
    assert len([ln for ln in weakest.splitlines() if ln.startswith("  ") and "%" in ln]) == 5
    assert "Blocks that changed most (relative to the weight of the base):" in text
    assert "Blocks that changed least (relative to the weight of the base):" in text
    most = text.split("Blocks that changed most")[1].split("Blocks that changed least")[0]
    assert len([ln for ln in most.splitlines() if ln.startswith("  block")]) == 5
    assert "The recipe is saved inside the file: see it with 'anima-merger recipe FILE'." in text
    assert "See the warnings above for what is unverified." in text


def test_a_dynamic_rule_says_the_recipe_holds_the_energy(
    tmp_path: Path, files: tuple[Path, Path]
) -> None:
    result, dest = extract(tmp_path, *files, rule(RankMethod.SV_FRO, 0.9, 4), hash_sources=False)
    text = "\n".join(result_lines(result, dest.stat().st_size, warned=False))
    assert "the recipe does not record the energy" not in text
    assert "recorded in the recipe" in text
    assert "See the warnings above" not in text


def test_the_changes_of_blocks_read_as_percent(tmp_path: Path, files: tuple[Path, Path]) -> None:
    result, dest = extract(tmp_path, *files, fixed(2), hash_sources=False)
    text = "\n".join(result_lines(result, dest.stat().st_size, warned=False))
    top = max(result.summary.blocks, key=lambda b: b.relative_change)
    assert f"block {top.block}  {top.relative_change:.2%}" in text


def test_without_an_energy_or_block_changes_those_parts_are_left_out(
    tmp_path: Path, files: tuple[Path, Path]
) -> None:
    from dataclasses import replace

    result, dest = extract(tmp_path, *files, fixed(2), hash_sources=False)
    bare = replace(result, summary=replace(result.summary, energy_share=None, blocks=()))
    text = "\n".join(result_lines(bare, None, warned=False))
    assert "Energy kept" not in text and "Blocks that changed" not in text
    assert "Written: " in text and "(-)" in text
    assert dest.exists()
