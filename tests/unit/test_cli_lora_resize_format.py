"""The text and the CSV rows of `lora-resize`, built from plain values."""

from pathlib import Path

from anima_merger.cli_lora_resize_format import (
    CSV_COLUMNS,
    check_summary,
    csv_rows,
    spread_text,
)
from anima_merger.core.lora_resize_result import RankSpread, ResizeModule


def module(name: str, old: int, new: int, share: float | None, *, te: bool = False) -> ResizeModule:
    return ResizeModule(name, old, new, share, te)


def test_the_columns_are_fixed() -> None:
    assert CSV_COLUMNS == ("module", "part", "old_rank", "new_rank", "energy_kept")


def test_a_row_per_module_with_the_part_and_the_share_from_0_to_1() -> None:
    rows = csv_rows([module("blocks.0.q", 8, 4, 0.5), module("layers.1.k", 8, 8, 1.0, te=True)])
    assert rows == [["blocks.0.q", "dit", "8", "4", "0.5"], ["layers.1.k", "te", "8", "8", "1.0"]]


def test_the_energy_has_six_significant_digits() -> None:
    rows = csv_rows([module("m", 8, 4, 0.123456789), module("n", 8, 4, 1.0)])
    assert [row[4] for row in rows] == ["0.123457", "1.0"]


def test_a_small_energy_keeps_six_significant_digits() -> None:
    assert csv_rows([module("m", 8, 4, 0.00123456789)])[0][4] == "0.00123457"


def test_an_unknown_energy_is_an_empty_cell() -> None:
    assert csv_rows([module("m", 4, 2, None)]) == [["m", "dit", "4", "2", ""]]


def test_a_name_that_could_be_a_formula_is_neutralized_and_surrogates_are_escaped() -> None:
    rows = csv_rows(
        [module("=cmd", 1, 1, 1.0), module("-x", 1, 1, 1.0), module("a\udcffb", 1, 1, 1.0)]
    )
    assert [row[0] for row in rows] == ["'=cmd", "'-x", "a\\xffb"]


def test_the_spread_reads_as_min_median_max() -> None:
    assert spread_text(RankSpread(2, 3.5, 8)) == "min 2, median 3.5, max 8"
    assert spread_text(RankSpread(4, 4.0, 4)) == "min 4, median 4, max 4"


def test_the_check_summary_says_what_was_not_created() -> None:
    assert (
        check_summary(0, 1, csv="none")
        == "Check passed: 0 errors and 1 warning. Nothing was created."
    )
    assert check_summary(2, 0, csv="none").startswith("Check failed: 2 errors and 0 warnings.")
    assert "No LoRA was created" in check_summary(0, 0, csv="written")
    assert "would not start" in check_summary(1, 0, csv="written")
    failed = check_summary(0, 2, csv="failed")
    assert failed == (
        "Check passed: 0 errors and 2 warnings, but the CSV could not be written. "
        "Nothing was created."
    )


def test_without_a_scan_there_is_no_energy_line(tmp_path: Path) -> None:
    from anima_merger.cli_lora_resize_format import check_lines
    from anima_merger.core.lora_resize import check_lora_resize
    from tests.unit.lora_merge_helpers import make_lora
    from tests.unit.lora_resize_helpers import resize_request, sv_fro

    source = make_lora(tmp_path, "a.safetensors", rank=4)
    check = check_lora_resize(resize_request(source, sv_fro(0.9, 4)), scan=False)
    lines = check_lines(check)
    assert not [line for line in lines if "Energy kept" in line]
    assert any(line.startswith("Ranks after: ") for line in lines)
