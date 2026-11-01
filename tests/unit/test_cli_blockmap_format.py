"""The text of the `blockmap` summary, built from synthetic reports (no files, no printing)."""

import re
from pathlib import Path

from anima_merger.cli_blockmap_format import group_table_lines, summary_lines, top_blocks
from anima_merger.core.blockmap import BlockMapResult, SkippedFile, SkipReason
from anima_merger.core.blockmap.groups import group_maps
from anima_merger.core.blockmap.model import CellKey
from tests.unit.test_blockmap_groups import ADALN0, ATTN0, MLP0, MLP1, labels_of, mk


def result_of(
    maps: tuple[object, ...] = (),
    skipped: tuple[SkippedFile, ...] = (),
    links: tuple[Path, ...] = (),
    ignored: tuple[Path, ...] = (),
    folders: tuple[Path, ...] = (),
) -> BlockMapResult:
    return BlockMapResult(maps, skipped, links, ignored, folders)  # type: ignore[arg-type]


def two_unit_scene() -> BlockMapResult:
    maps = (
        mk("/r/a/x.safetensors", {ATTN0: 3.0, MLP0: 4.0, ADALN0: 0.0, MLP1: 3.0}),
        mk("/r/b/y.safetensors", {ATTN0: 3.0, MLP0: 4.0, MLP1: 3.0}),
    )
    return result_of(maps)


def test_the_first_line_counts_maps_units_and_skipped() -> None:
    result = two_unit_scene()
    lines = summary_lines(result, group_maps(result.maps, None), None)
    assert lines[0] == "2 LoRA mapped, 2 units, 0 skipped."


def test_the_first_line_uses_singular_for_one_unit() -> None:
    maps = (mk("/r/a/x.safetensors", {MLP0: 1.0}),)
    result = result_of(maps)
    assert summary_lines(result, group_maps(maps, None), None)[0] == (
        "1 LoRA mapped, 1 unit, 0 skipped."
    )


def test_the_table_has_one_row_per_group_in_report_order() -> None:
    maps = (
        mk("/r/a/x.safetensors", {MLP0: 1.0}, rank_max=8),
        mk("/r/b/y.safetensors", {MLP0: 1.0}, rank_max=16),
    )
    report = group_maps(maps, labels_of(("/r/a", "style")))
    lines = group_table_lines(report)
    assert lines[0].split() == [
        "kind",
        "group",
        "n",
        "self",
        "cross",
        "mlp",
        "adaln",
        "top",
        "blocks",
    ]
    rows = [line.split()[:2] for line in lines[1:]]
    assert rows == [[g.kind, g.name] for g in report.groups]
    assert ["type", "style"] in rows and ["type", "unlabeled"] in rows
    assert ["rank", "8"] in rows and ["rank", "16"] in rows


def test_percentages_are_medians_rounded_to_whole_percent() -> None:
    maps = (mk("/r/a/x.safetensors", {ATTN0: 3.0, MLP0: 4.0, MLP1: 3.0}),)
    report = group_maps(maps, None)
    (row,) = [ln for ln in group_table_lines(report) if ln.split()[:2] == ["type", "unlabeled"]]
    cells = row.split()
    # shares: self 3/10, cross 0, mlp 7/10, adaln 0
    assert cells[2:7] == ["1", "30%", "0%", "70%", "0%"]


def test_top_blocks_are_the_three_highest_with_ties_to_the_lower_block() -> None:
    maps = (
        mk(
            "/r/a/x.safetensors",
            {
                CellKey.main(2, "mlp"): 1.0,
                CellKey.main(5, "mlp"): 4.0,
                CellKey.main(7, "mlp"): 1.0,
                CellKey.main(9, "mlp"): 1.0,
                CellKey.main(11, "mlp"): 4.0,
            },
        ),
    )
    group = group_maps(maps, None).groups[0]
    assert top_blocks(group) == (5, 11, 2)
    (row,) = [ln for ln in group_table_lines(group_maps(maps, None)) if "unlabeled" in ln]
    assert row.endswith("5 11 2")


def test_blocks_are_printed_without_leading_zeros() -> None:
    maps = (mk("/r/a/x.safetensors", {CellKey.main(0, "mlp"): 2.0, MLP1: 1.0}),)
    (row,) = [ln for ln in group_table_lines(group_maps(maps, None)) if "unlabeled" in ln]
    assert row.split()[-3:] == ["0", "1", "2"]


def test_columns_widen_for_a_long_group_name() -> None:
    maps = (
        mk("/r/a/x.safetensors", {MLP0: 1.0}),
        mk("/r/b/z.safetensors", {MLP0: 1.0}, fmt="peft", te=1),
    )
    lines = group_table_lines(group_maps(maps, None))
    assert any("peft+te" in ln for ln in lines)
    # the number columns start at the same place on every line, header included
    assert len({re.match(r"\S+\s+\S+\s+", ln).end() for ln in lines}) == 1  # type: ignore[union-attr]


def test_hostile_group_and_path_text_is_sanitized() -> None:
    maps = (mk("/r/a/x.safetensors", {MLP0: 1.0}, fmt="ko\x1b[2Jhya"),)
    skipped = (
        SkippedFile(Path("/r/e\x1b]0;x\x07vil\nname.safetensors"), SkipReason.DAMAGED, "m\x1b"),
    )
    result = result_of(
        maps, skipped, (Path("/l\x1bink"),), (Path("/p\x1bickle.ckpt"),), (Path("/f\x1bd"),)
    )
    text = "\n".join(summary_lines(result, group_maps(maps, None), Path("/o\x1but")))
    assert "\x1b" not in text and "\x07" not in text
    assert "\\x1b" in text and "\\x0a" in text


def test_skipped_files_show_path_reason_and_message() -> None:
    skipped = (
        SkippedFile(
            Path("/r/ckpt.safetensors"),
            SkipReason.NOT_A_LORA,
            "this is a checkpoint. Choose a LoRA",
        ),
        SkippedFile(
            Path("/r/big.safetensors"), SkipReason.UNSUPPORTED_GENERATION, "40 blocks. Not yet"
        ),
    )
    maps = (mk("/r/a/x.safetensors", {MLP0: 1.0}),)
    lines = summary_lines(result_of(maps, skipped), group_maps(maps, None), None)
    assert lines[0].endswith("2 skipped.")
    text = "\n".join(lines)
    assert "Skipped files" in text
    assert "/r/ckpt.safetensors" in text and "not_a_lora" in text and "Choose a LoRA" in text
    assert "/r/big.safetensors" in text and "unsupported_generation" in text


def test_null_maps_are_listed_with_an_explanation() -> None:
    maps = (mk("/r/a/x.safetensors", {MLP0: 1.0}), mk("/r/n/null.safetensors", {}))
    report = group_maps(maps, None)
    assert report.null_maps
    text = "\n".join(summary_lines(result_of(maps), report, None))
    assert "/r/n/null.safetensors" in text
    assert "change nothing in the DiT" in text and "left out of the groups" in text


def test_what_the_scan_left_out_is_reported_like_inspect() -> None:
    result = result_of(links=(Path("/l"),), ignored=(Path("/p.ckpt"),), folders=(Path("/denied"),))
    text = "\n".join(summary_lines(result, group_maps((), None), None))
    assert "Skipped links: 1" in text
    assert "Ignored pickle files: 1" in text
    assert "Folders that could not be read: 1" in text and "/denied" in text


def test_zero_maps_say_so_and_have_no_table() -> None:
    skipped = (
        SkippedFile(Path("/r/c.safetensors"), SkipReason.NOT_A_LORA, "a checkpoint. Choose a LoRA"),
    )
    lines = summary_lines(result_of(skipped=skipped), group_maps((), None), Path("/out"))
    assert lines[0] == "No LoRA could be mapped."
    text = "\n".join(lines)
    assert "kind" not in text and "Reliability" not in text
    assert "/r/c.safetensors" in text and "Choose a LoRA" in text
    assert lines[-1] == "Tables written to: /out"


def test_the_footer_has_the_reliability_and_the_output_folder_only_when_given() -> None:
    result = two_unit_scene()
    report = group_maps(result.maps, None)
    without = summary_lines(result, report, None)
    assert any(ln.startswith("Reliability: probable.") for ln in without)
    assert any("Medians do not add up to 100%" in ln for ln in without)
    assert not any(ln.startswith("Tables written to") for ln in without)
    with_out = summary_lines(result, report, Path("/some/out"))
    assert with_out[-1] == "Tables written to: /some/out"


def test_the_table_has_a_title_saying_what_the_numbers_are() -> None:
    result = two_unit_scene()
    lines = summary_lines(result, group_maps(result.maps, None), None)
    title = lines.index("Median share of the update, by group (n = training folders)")
    assert lines[title + 1].startswith("kind")


def test_zero_maps_have_no_table_title() -> None:
    result = result_of()
    text = "\n".join(summary_lines(result, group_maps((), None), None))
    assert "Median share" not in text
