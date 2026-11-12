"""The text of `analyze` for a LoRA: every section, as pure functions of the analysis."""

import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.cli_analyze_lora_format import lora_lines
from anima_merger.core.analyze_types import NameList
from anima_merger.core.io import read_header
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_types import CellRow, LoraAnalysis, WeightMeasures
from tests.unit.cli_analyze_lora_helpers import declared_metadata, make_loha, make_lora

BAR = 40
BLOCK_LINE = re.compile(r"^\s+block\s+(\d+)\s+([0-9.]+)%\s*(#*)$")


def analysis_of(path: Path, **kwargs: object) -> LoraAnalysis:
    return analyze_lora(read_header(path), **kwargs)  # type: ignore[arg-type]


def text(analysis: LoraAnalysis, *, weights_read: bool = True) -> str:
    return "\n".join(lora_lines(analysis, weights_read=weights_read))


def first(lines: list[str], wanted: Callable[[str], bool]) -> str:
    found = [line for line in lines if wanted(line)]
    assert found, "no such line"
    return found[0]


def section(report: str, title: str) -> list[str]:
    """The lines from the one that starts with `title` up to the next line that is not indented."""
    lines = report.splitlines()
    assert any(line.startswith(title) for line in lines), title
    start = next(i for i, line in enumerate(lines) if line.startswith(title))
    taken = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith(" "):
            break
        taken.append(line)
    return taken


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("lora_text")


@pytest.fixture(scope="module")
def rich(folder: Path) -> LoraAnalysis:
    path = make_lora(folder, "rich.safetensors", text_encoder=True, metadata=declared_metadata())
    return analysis_of(path)


def with_energies(analysis: LoraAnalysis, energies: list[float]) -> LoraAnalysis:
    """The analysis with one cell per block of these energies (the heatmap oracle)."""
    assert analysis.weights is not None
    total = sum(energies)
    shares = [e / total if total else 0.0 for e in energies]
    cells = tuple(
        CellRow(i, "mlp", None, 1, e, e**0.5, share)
        for i, (e, share) in enumerate(zip(energies, shares, strict=True))
    )
    weights: WeightMeasures = replace(
        analysis.weights, block_count=len(energies), cells=cells, dit_energy=total
    )
    return replace(analysis, weights=weights)


def test_the_file_section_names_the_file_format_size_and_storage_types(rich: LoraAnalysis) -> None:
    lines = text(rich).splitlines()
    assert lines[0] == "File: rich.safetensors (359.4 KB, 1932 tensors, 62020 parameters)"
    assert lines[1] == "Format: kohya"
    assert "Storage types:" in lines and "  BF16: 1932 tensors, 62020 parameters" in lines


def test_a_guessed_generation_says_how_it_was_decided_and_advises_source_blocks(
    rich: LoraAnalysis,
) -> None:
    line = first(text(rich).splitlines(), lambda x: x.startswith("Generation:"))
    assert "28 blocks" in line and "Anima 2B" in line
    assert "guess" in line and "--source-blocks" in line
    assert "da verificare su Anima" in line
    assert not any(x.strip().startswith("note:") for x in text(rich).splitlines())


def test_a_given_generation_is_stated_without_the_advice(folder: Path) -> None:
    analysis = analysis_of(
        make_lora(folder, "given.safetensors"), source_blocks=40, read_weights=False
    )
    line = first(
        text(analysis, weights_read=False).splitlines(), lambda x: x.startswith("Generation:")
    )
    assert "40 blocks" in line and "given" in line and "--source-blocks" not in line


def test_a_stamped_generation_says_it_comes_from_the_file(folder: Path) -> None:
    from dataclasses import replace as swap

    analysis = analysis_of(make_lora(folder, "stamp.safetensors"), read_weights=False)
    assert analysis.generation is not None
    stamped = swap(analysis, generation=swap(analysis.generation, how="stamp"))
    line = first(
        text(stamped, weights_read=False).splitlines(), lambda x: x.startswith("Generation:")
    )
    assert "stamp" in line and "--source-blocks" in line


def test_the_modules_section_counts_groups_ranks_alpha_and_scale(rich: LoraAnalysis) -> None:
    lines = section(text(rich), "Modules:")
    report = "\n".join(lines)
    assert lines[0].startswith("Modules: 644")
    assert re.search(r"blocks\s+\S*\s*\d+ modules", report) and "text_encoder" in report
    assert "Rank: min 4, median 4, max 4" in report and "4: 644 modules" in report
    assert "Alpha: 4" in report and "Scale (alpha / rank): 1" in report


def test_several_ranks_are_listed_with_their_counts(folder: Path) -> None:
    from tests.unit.lora_analysis_helpers import header_of

    header = header_of(
        folder, blocks=1, ranks={"blocks.0.self_attn.q_proj": 8, "blocks.0.mlp.layer1": 8}
    )
    report = text(analyze_lora(header, read_weights=False), weights_read=False)
    rank = first(report.splitlines(), lambda x: x.strip().startswith("Rank:"))
    assert "min 2, median 2, max 8" in rank and "2: " in rank and "8: 2 modules" in rank


def test_declared_dim_and_alpha_are_compared_with_the_real_ones(rich: LoraAnalysis) -> None:
    line = first(text(rich).splitlines(), lambda x: "Declared in the metadata" in x)
    assert "dim 4" in line and "alpha 4" in line and "matches" in line
    assert "probabile" in line


def test_a_declared_value_that_differs_or_is_missing_is_said_plainly(folder: Path) -> None:
    path = make_lora(
        folder, "d.safetensors", metadata={"ss_network_dim": "99", "ss_network_alpha": "x"}
    )
    analysis = analysis_of(path, read_weights=False)
    line = first(
        text(analysis, weights_read=False).splitlines(), lambda x: "Declared in the metadata" in x
    )
    assert "dim 99" in line and "does not match" in line and "alpha not readable" in line
    assert analysis.network is not None
    bare = replace(
        analysis,
        network=replace(
            analysis.network,
            dim_declared=None,
            alpha_declared=None,
            dim_matches=None,
            alpha_matches=None,
            alpha_unreadable=False,
        ),
    )
    line = first(
        text(bare, weights_read=False).splitlines(), lambda x: "Declared in the metadata" in x
    )
    assert "dim not declared" in line and "alpha not declared" in line


def test_findings_are_warning_lines_with_their_label(folder: Path) -> None:
    analysis = analysis_of(make_lora(folder, "Anima-TURBO-lora.safetensors"), read_weights=False)
    report = text(analysis, weights_read=False)
    assert any(x.startswith("Findings: 1 finding") for x in report.splitlines())
    warnings = [x for x in report.splitlines() if x.startswith("warning:")]
    assert warnings and any("turbo" in x.lower() for x in warnings)
    assert all(x.rstrip().endswith(")") for x in warnings)
    assert any("(reliability: probabile)" in x for x in warnings)


def test_no_findings_is_said(folder: Path) -> None:
    analysis = analysis_of(
        make_lora(folder, "plain.safetensors", values="zeros"), read_weights=False
    )
    assert "Findings: none" in text(analysis, weights_read=False).splitlines()


def test_the_weights_section_gives_the_norms_and_the_share_per_component(
    rich: LoraAnalysis,
) -> None:
    lines = section(text(rich), "Weights")
    report = "\n".join(lines)
    assert rich.weights is not None
    assert f"DiT norm {rich.weights.dit_norm:.6g}" in report
    assert f"text encoder norm {rich.weights.text_encoder.norm:.6g}" in report
    for component in ("self_attn", "cross_attn", "mlp", "adaln"):
        assert re.search(rf"{component}\s+[0-9.]+%", report)
    assert "certo" in lines[0]


def test_the_heatmap_has_one_line_per_block_with_a_bar_scaled_to_the_strongest(
    rich: LoraAnalysis,
) -> None:
    energies = [float(i + 1) for i in range(28)]
    report = text(with_energies(rich, energies))
    rows = [m for line in report.splitlines() if (m := BLOCK_LINE.match(line))]
    assert [int(m[1]) for m in rows] == list(range(28))
    bars = {int(m[1]): len(m[3]) for m in rows}
    assert bars[27] == BAR and bars[13] == 20 and bars[0] == 1
    assert rows[27][2] == "6.9" and rows[0][2] == "0.2"
    assert "da verificare" in "\n".join(section(report, "Weights"))


def test_the_heatmap_of_40_blocks_has_40_lines_and_every_bar_fits(folder: Path) -> None:
    analysis = analysis_of(make_lora(folder, "forty.safetensors", blocks=40))
    assert analysis.weights is not None and analysis.weights.block_count == 40
    rows = [m for line in text(analysis).splitlines() if (m := BLOCK_LINE.match(line))]
    assert len(rows) == 40 and max(len(m[3]) for m in rows) == BAR
    assert all(len(m[3]) <= BAR for m in rows)


def test_a_block_without_energy_has_an_empty_bar_and_all_zero_has_no_division(
    rich: LoraAnalysis,
) -> None:
    report = text(with_energies(rich, [0.0, 1.0, 3.0]))
    rows = {int(m[1]): m for line in report.splitlines() if (m := BLOCK_LINE.match(line))}
    assert sorted(rows) == [0, 1, 2]
    assert rows[0][3] == "" and len(rows[2][3]) == BAR and len(rows[1][3]) == 13
    flat = text(with_energies(rich, [0.0, 0.0]))
    assert [m[3] for line in flat.splitlines() if (m := BLOCK_LINE.match(line))] == ["", ""]


def test_cells_outside_the_main_blocks_are_summarized_on_one_line(rich: LoraAnalysis) -> None:
    assert rich.weights is not None
    extra = (
        CellRow(None, None, "llm_adapter", 3, 4.0, 2.0, 0.25),
        CellRow(None, None, "final_layer", 1, 1.0, 1.0, 0.0625),
    )
    changed = replace(rich, weights=replace(rich.weights, cells=(*rich.weights.cells, *extra)))
    lines = [x for x in text(changed).splitlines() if x.startswith("  Outside the main blocks")]
    assert len(lines) == 1
    assert "llm_adapter 25.0%" in lines[0] and "final_layer 6.2%" in lines[0]
    none = [x for x in text(rich).splitlines() if x.startswith("  Outside the main blocks")]
    assert len(none) == 1


def test_the_effective_rank_is_given_at_90_and_95_percent(rich: LoraAnalysis) -> None:
    lines = section(text(rich), "Effective rank")
    report = "\n".join(lines)
    ranks90 = sorted(r.effective_rank_90 for r in rich.modules if r.effective_rank_90)
    assert "certo" in lines[0]
    assert re.search(rf"90%: median \S+, max {ranks90[-1]} ", report)
    assert re.search(r"95%: median \S+, max \d+", report)


def test_zero_and_negligible_modules_are_counted_with_the_first_names(rich: LoraAnalysis) -> None:
    assert rich.weights is not None
    weights = replace(
        rich.weights,
        zero_modules=2,
        negligible=NameList(25, ("blocks.0.a", "blocks.0.b", "blocks.1.c")),
        unreadable=NameList(1, ("blocks.9.q",)),
    )
    report = text(replace(rich, weights=weights))
    lines = section(report, "Zero and negligible modules")
    joined = "\n".join(lines)
    assert "2 with a norm of exactly 0" in joined and "25 negligible" in joined
    assert "blocks.0.a, blocks.0.b, blocks.1.c and 22 more" in joined
    assert any("could not be read" in x and "blocks.9.q" in x for x in report.splitlines())


def test_a_lora_with_no_negligible_module_says_none(rich: LoraAnalysis) -> None:
    assert rich.weights is not None
    clean = replace(rich, weights=replace(rich.weights, zero_modules=0, negligible=NameList()))
    assert "Zero and negligible modules: none" in text(clean).splitlines()


def test_header_only_replaces_the_weights_sections_with_one_line(folder: Path) -> None:
    analysis = analysis_of(make_lora(folder, "h.safetensors"), read_weights=False)
    report = text(analysis, weights_read=False)
    line = first(report.splitlines(), lambda x: x.startswith("Weights: not read"))
    assert "--header-only" in line
    for gone in ("Effective rank", "Zero and negligible", "DiT norm", "  block "):
        assert gone not in report


def test_the_declared_training_settings_are_grouped_and_labelled(rich: LoraAnalysis) -> None:
    lines = section(text(rich), "Training settings")
    report = "\n".join(lines)
    assert "probabile" in lines[0] and "not measured" in lines[0]
    assert "ss_optimizer: AdamW8bit" in report and "ss_learning_rate: 0.0001" in report
    assert "ss_epoch: not readable" in report
    assert re.search(r"ss_training_comment: c+\.\.\.c+ \(shortened\)", report)
    assert "ss_noise_offset: 0.05" in report and "ss_sd_model_name: anima-base" in report
    assert "ss_training_started_at: 2025-01-02T04:04:05Z" in report
    assert "duration: 1 h 00 min (3600 s)" in report
    assert "10_acl" in report
    other = first(lines, lambda x: "Other keys" in x)
    assert "2" in other and "ss_unknown_key" not in report


def test_a_file_without_training_settings_says_so(folder: Path) -> None:
    analysis = analysis_of(make_lora(folder, "n.safetensors"), read_weights=False)
    bare = replace(analysis, training=type(analysis.training)())
    assert "Training settings: none declared" in text(bare, weights_read=False).splitlines()


def test_the_tags_are_listed_per_folder_with_the_image_count(rich: LoraAnalysis) -> None:
    lines = section(text(rich), "Tags")
    report = "\n".join(lines)
    assert "probabile" in lines[0]
    assert "10_acl" in report and "20 images" in report and "2_extra" in report
    assert "acl: 20" in report and "1girl: 20" in report
    first_folder = lines[
        1 : lines.index("  2_extra: about 3 images (estimated from the most frequent tag)")
    ]
    assert len([x for x in first_folder if x.startswith("    ")]) == 10
    assert "top 10 of 30 tags" in report


def test_an_estimated_image_count_is_marked(rich: LoraAnalysis) -> None:
    extra = next(f for f in rich.tags.folders if f.folder == "2_extra")
    assert extra.images_estimated or extra.images == 3
    estimated = replace(
        rich,
        tags=replace(rich.tags, folders=(replace(rich.tags.folders[0], images_estimated=True),)),
    )
    assert "(estimated" in "\n".join(section(text(estimated), "Tags"))


def test_tags_that_are_absent_or_unreadable_are_said(rich: LoraAnalysis) -> None:
    absent = replace(rich, tags=replace(rich.tags, state="absent", folders=(), candidates=()))
    assert "Tags: none in this file" in text(absent).splitlines()
    assert "Trigger candidates" not in text(absent)
    unreadable = replace(
        rich, tags=replace(rich.tags, state="unreadable", folders=(), candidates=())
    )
    assert any("not readable" in x for x in section(text(unreadable), "Tags"))


def test_the_likely_trigger_and_where_it_matched_are_given(rich: LoraAnalysis) -> None:
    lines = section(text(rich), "Trigger candidates")
    report = "\n".join(lines)
    assert "probabile" in lines[0]
    likely = first(lines, lambda x: "likely trigger" in x)
    assert "'acl'" in likely and "output name" in likely and "10_acl" in likely
    assert "20 of 20 images" in likely
    always = [x for x in lines if "always in the captions" in x]
    assert any("'photo'" in x for x in always) and "common description" in report


def test_no_candidates_is_said(rich: LoraAnalysis) -> None:
    bare = replace(rich, tags=replace(rich.tags, candidates=(), candidates_total=0))
    assert "Trigger candidates: none found" in text(bare).splitlines()


def test_an_estimated_candidate_is_marked(rich: LoraAnalysis) -> None:
    candidate = replace(rich.tags.candidates[0], images_estimated=True)
    marked = replace(rich, tags=replace(rich.tags, candidates=(candidate,), candidates_total=3))
    report = text(marked)
    assert "image count estimated" in report and "and 2 more" in report


def test_the_recipe_of_this_app_points_to_the_recipe_command(folder: Path) -> None:
    from tests.unit.lora_merge_helpers import entry, merge
    from tests.unit.lora_merge_helpers import make_lora as make_source

    sources = [entry(make_source(folder, f"s{n}.safetensors", seed=n)) for n in (1, 2)]
    _, merged = merge(folder, sources)
    report = text(analysis_of(merged, read_weights=False), weights_read=False)
    line = first(report.splitlines(), lambda x: x.startswith("Recipe of this app"))
    assert "anima-merger recipe FILE" in line and "s1.safetensors" in line


def test_a_recipe_that_cannot_be_read_is_said(folder: Path) -> None:
    from anima_merger.core.recipe import RECIPE_KEY

    path = make_lora(folder, "r.safetensors", metadata={RECIPE_KEY: "{nope"})
    report = text(analysis_of(path, read_weights=False), weights_read=False)
    assert "Recipe of this app that could not be read" in report


def test_a_file_without_a_recipe_prints_no_recipe_line(rich: LoraAnalysis) -> None:
    assert "Recipe" not in text(rich)


def test_a_variant_shows_the_header_sections_and_the_weights_note(folder: Path) -> None:
    analysis = analysis_of(make_loha(folder))
    report = text(analysis)
    assert "File: loha.safetensors" in report and "type: LoHa" in report
    assert "Weights: not measured" in report and "plain LoRAs only" in report
    assert "ss_optimizer: Lion" in report
    assert "Findings: none" in report.splitlines()
    for gone in ("Effective rank", "  block ", "Rank:"):
        assert gone not in report
    assert "Generation: not decided" in report


def test_a_turbo_sign_of_a_variant_is_shown(folder: Path) -> None:
    analysis = analysis_of(make_loha(folder, "turbo-loha.safetensors"))
    assert "Turbo" in text(analysis) and "file name" in text(analysis)


def test_nothing_from_the_file_reaches_the_text_raw(folder: Path) -> None:
    metadata = {
        "ss_output_name": "ok",
        "ss_training_comment": "a\x1b[2Jb ‮evil",
        "ss_optimizer": "x​y",
        "ss_tag_frequency": '{"\\u202efolder\\u001b": {"t\\u202eag\\u001b": 3}}',
    }
    path = make_lora(folder, "e‮x\x1b.safetensors", metadata=metadata)
    report = text(analysis_of(path, read_weights=False), weights_read=False)
    for bad in ("\x1b", "‮", "​"):
        assert bad not in report
    assert "<U+001B>" in report or "\\x1b" in report


def test_a_folder_without_a_name_is_shown_as_such(rich: LoraAnalysis) -> None:
    from anima_merger.core.lora_training_dataset import DatasetFolder

    nameless = replace(
        rich,
        training=replace(
            rich.training,
            dataset=replace(rich.training.dataset, folders=(DatasetFolder("", 9, 69),)),
        ),
        tags=replace(rich.tags, folders=(replace(rich.tags.folders[0], folder=""),)),
    )
    report = text(nameless)
    assert "folder (no name): 9 repeats, 69 images" in report
    assert "  (no name): 20 images" in report


def test_dataset_folders_with_partial_or_unreadable_information_are_said(
    rich: LoraAnalysis,
) -> None:
    from anima_merger.core.lora_training_dataset import DatasetFolder

    dataset = replace(
        rich.training.dataset,
        folders=(DatasetFolder("a", None, 5), DatasetFolder("b", None, None)),
        folders_total=5,
        folders_readable=False,
        resolution="1024x1024",
    )
    report = text(replace(rich, training=replace(rich.training, dataset=dataset)))
    assert "dataset folders: not readable" in report and "resolution: 1024x1024" in report
    assert "folder a: 5 images" in report and "folder b: no counts" in report
    assert "... and 3 more folders" in report


def test_a_tag_folder_without_a_count_and_with_more_folders_is_said(rich: LoraAnalysis) -> None:
    folder = replace(rich.tags.folders[0], images=None)
    tags = replace(rich.tags, folders=(folder,), folders_total=4)
    report = text(replace(rich, tags=tags))
    assert "image count not known" in report and "... and 3 more folders" in report


def test_a_lora_without_ranks_or_network_prints_only_the_module_count(rich: LoraAnalysis) -> None:
    bare = replace(rich, ranks=None, network=None, modules=(), groups=())
    lines = section(text(bare), "Modules:")
    assert lines == ["Modules: 644 in total"]


def test_no_module_with_an_update_is_said(rich: LoraAnalysis) -> None:
    flat = replace(
        rich,
        modules=tuple(
            replace(m, effective_rank_90=0, effective_rank_95=None) for m in rich.modules
        ),
    )
    report = text(flat)
    assert "90%: no module with an update could be measured" in report
    assert "95%: no module with an update could be measured" in report


def test_a_note_that_only_repeats_the_guess_is_not_printed_but_other_notes_are(
    rich: LoraAnalysis,
) -> None:
    from anima_merger.core.remap_lora_text import assumed_source

    assert rich.generation is not None
    repeat = assumed_source(rich.generation.blocks)
    only = replace(rich, generation=replace(rich.generation, notes=(repeat,)))
    assert "  note:" not in text(only)
    more = replace(rich, generation=replace(rich.generation, notes=(repeat, "stamp says 40")))
    notes = [x for x in text(more).splitlines() if x.startswith("  note:")]
    assert notes == ["  note: stamp says 40"]
    stamped = replace(
        rich.generation, how="stamp", notes=("The remap stamp of this file says 40 blocks",)
    )
    lines = text(replace(rich, generation=stamped)).splitlines()
    assert "  note: The remap stamp of this file says 40 blocks" in lines


def test_a_bar_for_a_share_that_is_not_a_number_is_empty() -> None:
    from anima_merger.cli_analyze_lora_weights import bar

    assert bar(float("nan"), 1.0) == "" and bar(float("inf"), 1.0) == ""
    assert bar(1.0, float("inf")) == "" and bar(1.0, float("nan")) == ""
    assert bar(1.0, 1.0) == "#" * BAR


def test_the_percent_helper_is_shared_by_the_weights_and_the_declared_text(
    rich: LoraAnalysis,
) -> None:
    from anima_merger.cli_format import percent

    assert percent(0.069) == "6.9%" and percent(1.0, 0) == "100%" and percent(0.0) == "0.0%"
    report = text(with_energies(rich, [1.0, 3.0]))
    assert "25.0%" in report and "75.0%" in report
    assert "(100%)" in text(rich)
