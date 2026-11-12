"""`compat --json` and `--csv`: destinations checked first, documents read back, neutral cells."""

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_compat
from anima_merger.cli_compat_csv import COMPAT_COLUMNS, compat_rows
from anima_merger.core.compat_export import compat_document
from anima_merger.core.compat_types import CompatReport
from tests.unit.compat_cli_helpers import (
    collide_in,
    lora_pair_unrelated,
    run_compat,
)
from tests.unit.compat_helpers import factors_lora, random_fn, run_paths

HEADER = [
    "a", "b", "a_index", "b_index", "strength_a", "strength_b", "scope", "block", "component",
    "share_a", "share_b", "significant", "cosine", "overlap", "chance", "overlap_adjusted",
    "strength_ratio", "cosine_light", "overlap_light", "strength_light", "pair_light",
]  # fmt: skip


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    fn_a, fn_b = collide_in(range(14, 19))
    return (
        factors_lora(tmp_path, "a.safetensors", fn_a, text_encoder=True),
        factors_lora(tmp_path, "b.safetensors", fn_b, text_encoder=True),
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# --- JSON ----------------------------------------------------------------------------------


def test_json_is_written_after_the_report_and_reads_back_as_the_document_of_the_report(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "out" / "report.json"
    dest.parent.mkdir()
    code, out, err = run_compat(capsys, "--lora", pair[0], "--lora", pair[1], "--json", dest)
    assert (code, err) == (0, "")
    lines = out.rstrip().splitlines()
    assert lines[-1].startswith(f"Written: {dest} (") and lines[-1].endswith(" KB)")
    text = dest.read_text(encoding="utf-8")
    assert text.endswith("\n")
    document = json.loads(text)
    assert document["kind"] == "compat" and document["schema_version"] == 1
    expected = json.loads(json.dumps(compat_document(run_paths(*pair))))
    assert document == expected


def test_the_json_names_files_by_name_only_never_by_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(tmp_path, "mychar.safetensors", random_fn(1))
    dest = tmp_path / "r.json"
    code, _, _ = run_compat(capsys, "--lora", a, "--lora", a, "--lora", a, "--json", dest)
    assert code == 0
    text = dest.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and str(tmp_path.parent) not in text
    document = json.loads(text)
    assert any("given 3 times" in f["message"] for f in document["findings"])
    assert any(f["message"].startswith("'mychar.safetensors': ") for f in document["findings"])


def test_a_refused_json_destination_stops_the_run_before_any_work(
    tmp_path: Path,
    pair: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("the work started")

    monkeypatch.setattr(cli_compat, "check_compatibility", must_not_run)
    existing = tmp_path / "there.json"
    existing.write_text("keep me", encoding="utf-8")
    for dest, wanted in ((existing, "already exists"), (tmp_path / "x.txt", ".json")):
        code, out, err = run_compat(capsys, "--lora", pair[0], "--lora", pair[1], "--json", dest)
        assert (code, out) == (1, "")
        assert wanted in err and "AssertionError" not in err
    assert existing.read_text(encoding="utf-8") == "keep me"


def test_a_refused_csv_destination_stops_the_run_before_any_work(
    tmp_path: Path,
    pair: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("the work started")

    monkeypatch.setattr(cli_compat, "check_compatibility", must_not_run)
    code, out, err = run_compat(
        capsys, "--lora", pair[0], "--lora", pair[1], "--csv", tmp_path / "r.json"
    )
    assert (code, out) == (1, "")
    assert ".csv" in err and "AssertionError" not in err


def test_a_lora_cannot_be_the_destination_of_the_report(
    pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    before = pair[0].read_bytes()
    code, _, err = run_compat(capsys, "--lora", pair[0], "--lora", pair[1], "--json", pair[0])
    assert code == 1 and ".json" in err
    assert pair[0].read_bytes() == before


# --- CSV -----------------------------------------------------------------------------------


def test_the_columns_are_the_ones_of_the_design() -> None:
    assert list(COMPAT_COLUMNS) == HEADER


def test_csv_has_one_row_per_pair_and_scope(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "r.csv"
    code, out, err = run_compat(capsys, "--lora", pair[0], "--lora", pair[1], "--csv", dest)
    assert (code, err) == (0, "")
    assert out.rstrip().splitlines()[-1].startswith(f"CSV written: {dest} (")
    with dest.open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == HEADER
    rows = read_csv(dest)
    report = run_paths(*pair)
    result = report.pairs[0]
    counts = {
        scope: sum(1 for r in rows if r["scope"] == scope) for scope in {r["scope"] for r in rows}
    }
    assert counts == {
        "total": 1,
        "block": 28,
        "component": len(result.components),
        "prompt": 1,
        "text_encoder": 1,
    }
    assert {(r["a"], r["b"]) for r in rows} == {("a.safetensors", "b.safetensors")}
    total = next(r for r in rows if r["scope"] == "total")
    assert float(total["cosine"]) == pytest.approx(result.total.cosine, rel=1e-5)
    assert float(total["strength_ratio"]) == pytest.approx(result.total.strength_ratio, rel=1e-5)
    assert total["block"] == "" and total["component"] == "" and total["significant"] == ""
    assert total["cosine_light"] == result.total_cosine_light
    assert total["overlap_light"] == result.total_overlap_light
    assert total["strength_light"] == result.total_strength_light
    assert {r["pair_light"] for r in rows} == {result.light.value}


def test_a_block_row_carries_its_shares_significance_and_lights(
    pair: tuple[Path, Path],
) -> None:
    report = run_paths(*pair)
    rows = [dict(zip(HEADER, row, strict=True)) for row in compat_rows(report)]
    blocks = [r for r in rows if r["scope"] == "block"]
    assert [r["block"] for r in blocks] == [str(n) for n in range(28)]
    source = report.pairs[0].blocks[16]
    row = blocks[16]
    assert float(row["share_a"]) == pytest.approx(source.share_a, rel=1e-5)
    assert float(row["share_b"]) == pytest.approx(source.share_b, rel=1e-5)
    assert row["significant"] == "true"
    assert float(row["cosine"]) == pytest.approx(1.0, abs=1e-5)
    assert row["cosine_light"] == "red" and row["overlap_light"] == "red"
    assert row["component"] == ""


def with_block(report: CompatReport, number: int, **changes: Any) -> CompatReport:
    first = report.pairs[0]
    block = replace(first.blocks[number], **changes)
    blocks = (*first.blocks[:number], block, *first.blocks[number + 1 :])
    return replace(report, pairs=(replace(first, blocks=blocks), *report.pairs[1:]))


def block_row(report: CompatReport, number: int) -> dict[str, str]:
    rows = [dict(zip(HEADER, row, strict=True)) for row in compat_rows(report)]
    return next(r for r in rows if r["scope"] == "block" and r["block"] == str(number))


def test_a_block_that_is_not_judged_has_empty_lights_and_significance_false(
    pair: tuple[Path, Path],
) -> None:
    changed = with_block(
        run_paths(*pair),
        0,
        significant=False,
        cosine_light=None,
        overlap_light=None,
        strength_light=None,
    )
    row = block_row(changed, 0)
    assert row["significant"] == "false"
    assert (row["cosine_light"], row["overlap_light"], row["strength_light"]) == ("", "", "")


def test_a_number_that_is_not_defined_is_an_empty_cell_and_a_negative_one_stays_a_number(
    pair: tuple[Path, Path],
) -> None:
    report = run_paths(*pair)
    measures = report.pairs[0].blocks[0].measures
    undefined = with_block(report, 0, measures=replace(measures, cosine=None))
    assert block_row(undefined, 0)["cosine"] == ""
    negative = with_block(report, 0, measures=replace(measures, cosine=-0.5))
    assert block_row(negative, 0)["cosine"] == "-0.5"  # numbers are never given a quote


def test_component_prompt_and_text_encoder_rows_have_their_names_and_no_lights(
    pair: tuple[Path, Path],
) -> None:
    report = run_paths(*pair)
    rows = [dict(zip(HEADER, row, strict=True)) for row in compat_rows(report)]
    components = [r for r in rows if r["scope"] == "component"]
    assert [r["component"] for r in components] == [c.component for c in report.pairs[0].components]
    prompt = next(r for r in rows if r["scope"] == "prompt")
    assert float(prompt["share_a"]) == pytest.approx(report.pairs[0].prompt.share_a, rel=1e-5)
    for row in (*components, prompt, next(r for r in rows if r["scope"] == "text_encoder")):
        assert (row["cosine_light"], row["overlap_light"], row["strength_light"]) == ("", "", "")


def test_a_pair_without_text_encoder_modules_has_no_text_encoder_row(
    tmp_path: Path,
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    rows = [dict(zip(HEADER, row, strict=True)) for row in compat_rows(run_paths(a, b))]
    assert not [r for r in rows if r["scope"] == "text_encoder"]


def test_every_pair_of_three_loras_has_its_rows_and_names_are_neutralized(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    names = ["=cmd.safetensors", "+x.safetensors", "-y.safetensors"]
    paths = [factors_lora(tmp_path, n, random_fn(i)) for i, n in enumerate(names)]
    dest = tmp_path / "r.csv"
    code, _, _ = run_compat(capsys, *[x for p in paths for x in ("--lora", p)], "--csv", dest)
    assert code == 0
    rows = read_csv(dest)
    assert {(r["a"], r["b"]) for r in rows} == {
        ("'=cmd.safetensors", "'+x.safetensors"),
        ("'=cmd.safetensors", "'-y.safetensors"),
        ("'+x.safetensors", "'-y.safetensors"),
    }
    assert all(not r["a"].startswith(("=", "+", "-", "@")) for r in rows)


def test_a_lora_name_with_a_lone_surrogate_is_escaped_in_the_cells(
    pair: tuple[Path, Path],
) -> None:
    report = run_paths(*pair)
    first = replace(report.pairs[0], name_a="a\udc80b", name_b="@c")
    rows = compat_rows(replace(report, pairs=(first,)))
    assert (rows[0][0], rows[0][1]) == ("a\\x80b", "'@c")


def test_csv_and_json_agree_for_a_pair_that_is_red_only_in_some_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fn_a, fn_b = collide_in(range(14, 16))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    json_dest, csv_dest = tmp_path / "r.json", tmp_path / "r.csv"
    code, _, _ = run_compat(
        capsys, "--lora", a, "--lora", b, "--json", json_dest, "--csv", csv_dest
    )
    assert code == 0
    pair = json.loads(json_dest.read_text(encoding="utf-8"))["pairs"][0]
    rows = read_csv(csv_dest)
    total = next(r for r in rows if r["scope"] == "total")
    assert pair["total_lights"] == {"cosine": "green", "overlap": "green", "strength": "green"}
    assert (total["cosine_light"], total["overlap_light"], total["strength_light"]) == (
        "green",
        "green",
        "green",
    )
    assert pair["light"] == "red" and {r["pair_light"] for r in rows} == {"red"}


def test_the_numbers_and_strengths_of_the_loras_stand_next_to_their_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [factors_lora(tmp_path, f"{n}.safetensors", random_fn(i)) for i, n in enumerate("abc")]
    dest, json_dest = tmp_path / "r.csv", tmp_path / "r.json"
    argv: list[str | Path] = ["--lora", paths[0], "--strength", "0.4", "--lora", paths[1],
            "--lora", paths[2], "--strength", "-0.5"]  # fmt: skip
    code, _, _ = run_compat(capsys, *argv, "--csv", dest, "--json", json_dest)
    assert code == 0
    keys = {
        (r["a"], r["b"], r["a_index"], r["b_index"], r["strength_a"], r["strength_b"])
        for r in read_csv(dest)
    }
    assert keys == {
        ("a.safetensors", "b.safetensors", "1", "2", "0.4", "1.0"),
        ("a.safetensors", "c.safetensors", "1", "3", "0.4", "-0.5"),
        ("b.safetensors", "c.safetensors", "2", "3", "1.0", "-0.5"),
    }
    pairs = json.loads(json_dest.read_text(encoding="utf-8"))["pairs"]
    assert [(p["number_a"], p["number_b"], p["strength_a"], p["strength_b"]) for p in pairs] == [
        (1, 2, 0.4, 1.0),
        (1, 3, 0.4, -0.5),
        (2, 3, 1.0, -0.5),
    ]
