"""The CSV table of `compat --epochs`: one row per epoch and scope."""

import csv
import io
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.cli_compat_epochs_csv import EPOCHS_COLUMNS, epochs_rows
from anima_merger.core.compat_epochs_types import EpochsReport
from tests.unit.compat_helpers import random_fn
from tests.unit.epochs_cli_helpers import growing_training
from tests.unit.epochs_helpers import compare, entries_of, write_epochs

COLUMNS = (
    "position", "file", "epoch", "steps", "scope", "block", "component", "norm", "share",
    "growth", "growth_unit", "movement", "cosine_previous", "cosine_final",
    "strength_equivalent_final", "relative_to_base",
)  # fmt: skip


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> EpochsReport:
    return compare(entries_of(growing_training(tmp_path_factory.mktemp("epochs_csv"))))


def by(rows: list[list[str]], column: str) -> list[str]:
    return [row[COLUMNS.index(column)] for row in rows]


def test_the_columns_are_these() -> None:
    assert EPOCHS_COLUMNS == COLUMNS


def test_there_is_a_row_per_epoch_and_scope(report: EpochsReport) -> None:
    rows = epochs_rows(report)
    per_epoch = 1 + len(report.blocks) + len(report.components)
    assert len(rows) == 5 * per_epoch
    assert all(len(row) == len(COLUMNS) for row in rows)
    first = rows[:per_epoch]
    assert by(first, "scope") == (
        ["total"] + ["block"] * len(report.blocks) + ["component"] * len(report.components)
    )
    assert by(first, "position") == ["1"] * per_epoch
    assert by(rows[per_epoch:], "position")[0] == "2"


def test_the_total_row_has_the_numbers_of_the_epoch(report: EpochsReport) -> None:
    rows = epochs_rows(report)
    total = rows[1 + len(report.blocks) + len(report.components)]  # the second epoch
    row = report.epochs[1]
    assert total[:7] == ["2", row.name, "2", "", "total", "", ""]
    assert total[7] == repr(float(f"{row.norm:.6g}"))
    assert total[8] == ""
    assert row.growth is not None and row.movement is not None
    assert total[9:12] == [
        repr(float(f"{row.growth:.6g}")), "per_epoch", repr(float(f"{row.movement:.6g}"))
    ]  # fmt: skip
    assert row.cosine_previous is not None and row.cosine_final is not None
    assert total[12] == repr(float(f"{row.cosine_previous:.6g}"))
    assert total[13] == repr(float(f"{row.cosine_final:.6g}"))
    assert total[15] == ""  # no base


def test_the_first_epoch_has_empty_cells_for_what_is_not_defined(report: EpochsReport) -> None:
    total = epochs_rows(report)[0]
    assert total[9:13] == ["", "", "", ""]


def test_block_rows_have_norm_and_share_only(report: EpochsReport) -> None:
    rows = epochs_rows(report)
    block = rows[1 + 5]  # block 5 of the first epoch
    assert block[4:7] == ["block", "5", ""]
    assert block[7] == repr(float(f"{report.blocks[5].norms[0]:.6g}"))
    assert block[8] == repr(float(f"{report.blocks[5].shares[0]:.6g}"))
    assert block[9:] == [""] * 7 and block[2:4] == ["1", ""]


def test_component_rows_have_the_norm_only(report: EpochsReport) -> None:
    component = report.components[0]
    row = epochs_rows(report)[1 + len(report.blocks)]
    assert row[4:7] == ["component", "", component.component]
    assert row[7] == repr(float(f"{component.norms[0]:.6g}"))
    assert row[8:] == [""] * 8


def test_a_base_fills_the_last_column_of_the_total_rows(report: EpochsReport) -> None:
    rows = tuple(replace(row, relative_to_base=0.125) for row in report.epochs)
    out = epochs_rows(replace(report, epochs=rows, base_given=True))
    totals = [row for row in out if row[4] == "total"]
    assert [row[15] for row in totals] == ["0.125"] * 5
    assert all(row[15] == "" for row in out if row[4] != "total")


@pytest.mark.parametrize("name", ["=cmd()", "+1", "-1+1", "@SUM(A1)", "\tx", "\rx"])
def test_a_file_name_a_spreadsheet_could_read_as_a_formula_gets_a_quote(
    report: EpochsReport, name: str
) -> None:
    rows = tuple(replace(row, name=name) for row in report.epochs)
    out = epochs_rows(replace(report, epochs=rows))
    assert set(by(out, "file")) == {"'" + name}


def test_a_component_name_is_made_safe_too(report: EpochsReport) -> None:
    components = (replace(report.components[0], component="=evil\udc80"),)
    out = epochs_rows(replace(report, components=components))
    assert by(out, "component")[1 + len(report.blocks)] == "'=evil\\x80"


def test_a_plain_name_and_quotes_survive_a_round_trip_through_a_csv_reader(
    report: EpochsReport,
) -> None:
    rows = tuple(replace(row, name='a,"b"\nc') for row in report.epochs)
    out = epochs_rows(replace(report, epochs=rows))
    buffer = io.StringIO()
    csv.writer(buffer).writerows([list(EPOCHS_COLUMNS), *out])
    back = list(csv.reader(io.StringIO(buffer.getvalue())))
    assert back[1][1] == 'a,"b"\nc' and len(back) == 1 + len(out)


def test_a_file_name_starting_with_a_dash_or_an_at_sign_is_quoted_from_a_real_run(
    tmp_path: Path,
) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(1)], output_name="@-x")
    out = epochs_rows(compare(entries_of(paths)))
    assert set(by(out, "file")) == {"'@-x-000001.safetensors", "'@-x.safetensors"}
