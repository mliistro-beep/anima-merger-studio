"""csv_rows: the columns, the cell formats and the neutralization of spreadsheet formulas."""

import csv
import io
import os
from pathlib import Path

import pytest

from anima_merger.core.inspect import (
    CSV_COLUMNS,
    CheckpointDetail,
    FileKind,
    FileReport,
    InspectResult,
    LoraDetail,
    csv_rows,
    inspect_paths,
)
from tests.synthetic import write_checkpoint, write_lora

EXPECTED_COLUMNS = [
    "path",
    "kind",
    "group",
    "size_bytes",
    "tensor_count",
    "lora_format",
    "dit_modules",
    "text_encoder_modules",
    "rank_min",
    "rank_max",
    "scale_min",
    "scale_max",
    "has_adaln",
    "has_extra_modules",
    "metadata_alpha",
    "metadata_alpha_unreadable",
    "metadata_alpha_disagrees",
    "block_count",
    "generation",
    "variant",
    "prefix",
    "dtypes",
    "error_type",
    "message",
]

LORA = LoraDetail(
    file_format="kohya",
    dit_modules=12,
    text_encoder_modules=0,
    rank_min=4,
    rank_max=8,
    scale_min=0.1,
    scale_max=1.0,
    has_adaln=True,
    has_extra_modules=False,
    metadata_alpha=None,
    metadata_alpha_unreadable=False,
    metadata_alpha_disagrees=False,
)
CKPT = CheckpointDetail(
    block_count=28,
    generation="anima-2b",
    variant=None,
    prefix="net.",
    dtypes=("BF16", "F32"),
)


def _result(*reports: FileReport) -> InspectResult:
    return InspectResult(reports=reports, skipped_links=(), ignored=(), unreadable_folders=())


def _report(name: str = "a.safetensors", **kw: object) -> FileReport:
    base: dict[str, object] = {
        "path": Path("/m") / name,
        "size_bytes": 10,
        "tensor_count": 2,
        "kind": FileKind.UNREADABLE,
        "group": "unreadable",
    }
    return FileReport(**(base | kw))  # type: ignore[arg-type]


def _row(report: FileReport) -> dict[str, str]:
    rows = csv_rows(_result(report))
    return dict(zip(rows[0], rows[1], strict=True))


def test_columns_are_fixed_and_come_first() -> None:
    assert list(CSV_COLUMNS) == EXPECTED_COLUMNS
    assert csv_rows(_result())[0] == CSV_COLUMNS
    assert len(csv_rows(_result())) == 1


def test_one_row_per_report_in_order() -> None:
    rows = csv_rows(_result(_report("b.safetensors"), _report("a.safetensors")))
    assert [r[0] for r in rows[1:]] == ["/m/b.safetensors", "/m/a.safetensors"]
    assert all(len(r) == len(CSV_COLUMNS) for r in rows)


def test_not_applicable_values_are_empty_cells() -> None:
    row = _row(_report(size_bytes=None, tensor_count=None))
    assert row["size_bytes"] == ""
    assert row["tensor_count"] == ""
    assert row["lora_format"] == row["dit_modules"] == row["has_adaln"] == ""
    assert row["block_count"] == row["dtypes"] == row["error_type"] == row["message"] == ""


def test_lora_cells() -> None:
    row = _row(_report(kind=FileKind.LORA, group="kohya+adaln", lora=LORA))
    assert row["lora_format"] == "kohya"
    assert row["dit_modules"] == "12"
    assert row["text_encoder_modules"] == "0"
    assert (row["rank_min"], row["rank_max"]) == ("4", "8")
    assert (row["scale_min"], row["scale_max"]) == ("0.1", "1.0")
    assert (row["has_adaln"], row["has_extra_modules"]) == ("true", "false")
    assert row["metadata_alpha"] == ""
    assert row["metadata_alpha_unreadable"] == "false"
    assert row["metadata_alpha_disagrees"] == "false"
    assert row["block_count"] == ""


def test_unreadable_metadata_alpha_is_a_true_cell_and_empty_for_non_loras() -> None:
    lora = LoraDetail(**{**LORA.__dict__, "metadata_alpha_unreadable": True})
    assert _row(_report(lora=lora))["metadata_alpha_unreadable"] == "true"
    assert (
        _row(_report(kind=FileKind.NOT_ANIMA, group="not-anima"))["metadata_alpha_unreadable"] == ""
    )


def test_floats_use_shortest_repr_with_a_dot() -> None:
    lora = LoraDetail(**{**LORA.__dict__, "scale_min": 1 / 3, "metadata_alpha": 1e-07})
    row = _row(_report(lora=lora))
    assert row["scale_min"] == repr(1 / 3)
    assert row["metadata_alpha"] == "1e-07"


def test_checkpoint_cells_join_dtypes_with_a_space() -> None:
    row = _row(_report(kind=FileKind.CHECKPOINT, group="checkpoint-28", checkpoint=CKPT))
    assert row["block_count"] == "28"
    assert row["generation"] == "anima-2b"
    assert row["variant"] == ""
    assert row["prefix"] == "net."
    assert row["dtypes"] == "BF16 F32"
    assert row["lora_format"] == ""


def test_error_cells() -> None:
    row = _row(_report(error_type="HeaderError", message="bad header"))
    assert (row["error_type"], row["message"]) == ("HeaderError", "bad header")


@pytest.mark.parametrize("text", ['=HYPERLINK("http:x","y")', "+1", "-x", "@SUM(A1)", "\tx", "\rx"])
def test_formula_starts_get_a_leading_quote(text: str) -> None:
    row = _row(_report(name=text + ".safetensors", error_type="E", message=text))
    assert row["path"] == "/m/" + text + ".safetensors"  # absolute paths start with "/"
    assert row["message"] == "'" + text


def test_path_starting_with_a_dangerous_char_is_quoted() -> None:
    row = _row(_report(path=Path("=cmd/x.safetensors")))
    assert row["path"] == "'=cmd/x.safetensors"


def test_numbers_are_not_touched() -> None:
    lora = LoraDetail(**{**LORA.__dict__, "metadata_alpha": -4.0})
    assert _row(_report(lora=lora))["metadata_alpha"] == "-4.0"


def test_messy_message_stays_one_record_and_unicode_survives() -> None:
    message = 'line1\nline2, "quoted"\r\nend'
    rep = _report(name="日本語 é.safetensors", error_type="E", message=message)
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows(csv_rows(_result(rep)))
    buffer.seek(0)
    back = list(csv.reader(buffer))
    assert len(back) == 2
    assert back[1][CSV_COLUMNS.index("message")] == message
    assert back[1][0].endswith("日本語 é.safetensors")


def test_every_kind_from_real_files(tmp_path: Path) -> None:
    write_checkpoint(tmp_path / "c.safetensors", blocks=28)
    write_lora(tmp_path / "l.safetensors", blocks=28)
    (tmp_path / "bad.safetensors").write_bytes(b"nope")
    (tmp_path / "x.ckpt").write_bytes(b"pickle")
    result = inspect_paths([tmp_path])
    rows = csv_rows(result)
    assert len(rows) == len(result.reports) + 1 == 4
    kinds = {r[1] for r in rows[1:]}
    assert {"checkpoint", "lora", "unreadable"} <= kinds


def test_a_lora_of_an_unknown_generation_has_an_empty_block_count() -> None:
    detail = CheckpointDetail(None, None, None, None, ("BF16",))
    row = _row(_report(kind=FileKind.UNSUPPORTED_GENERATION, checkpoint=detail))
    assert row["block_count"] == "" and row["generation"] == "" and row["dtypes"] == "BF16"


def test_lone_surrogates_of_a_file_name_are_written_as_hex_escapes() -> None:
    name = os.fsdecode(b"/m/bad\xff\xfe.safetensors")
    row = _row(_report(path=Path(name), error_type="E", message="can't read " + name))
    assert row["path"] == "/m/bad\\xff\\xfe.safetensors"
    assert row["message"] == "can't read /m/bad\\xff\\xfe.safetensors"
    for cell in csv_rows(_result(_report(path=Path(name))))[1]:
        cell.encode("utf-8")  # must not raise


def test_other_lone_surrogates_are_written_as_unicode_escapes() -> None:
    row = _row(_report(error_type="E", message="a\ud800b\udc10"))
    assert row["message"] == "a\\ud800b\\udc10"


@pytest.mark.parametrize(("blocks", "name"), [(28, "anima-2b"), (40, "anima-2.9b"), (None, None)])
def test_a_lora_row_leaves_block_count_and_generation_empty(
    blocks: int | None, name: str | None
) -> None:
    lora = LoraDetail(**{**LORA.__dict__, "min_blocks": blocks, "min_generation": name})
    row = _row(_report(kind=FileKind.LORA, lora=lora))
    assert row["block_count"] == "" and row["generation"] == ""
    assert row["variant"] == row["prefix"] == row["dtypes"] == ""
