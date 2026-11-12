"""analyze_lora, header part: format, generation, modules, ranks and alphas."""

from pathlib import Path

import pytest

from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_header import rank_distribution
from anima_merger.core.lora_analysis_types import LoraAnalysis, ModuleRow
from anima_merger.core.remap_errors import InvalidSourceGeneration
from anima_merger.core.remap_stamp import FROM_KEY, TO_KEY
from anima_merger.core.safety_types import Code, Reliability
from tests.unit.lora_analysis_helpers import (
    ADALN_MODULE,
    BLOCK_MODULE,
    EXTRAS,
    expected_alpha,
    header_of,
)

LLM = "llm_adapter.blocks.0.self_attn.q_proj"


def analyze(tmp_path: Path, **kwargs: object) -> LoraAnalysis:
    options = {key: kwargs.pop(key) for key in ("source_blocks",) if key in kwargs}
    return analyze_lora(header_of(tmp_path, **kwargs), read_weights=False, **options)  # type: ignore[arg-type]


def row_of(analysis: LoraAnalysis, module: str) -> ModuleRow | None:
    return next((r for r in analysis.modules if r.module == module), None)


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_every_block_of_every_generation_has_its_modules(tmp_path: Path, blocks: int) -> None:
    analysis = analyze(tmp_path, blocks=blocks)
    assert len(analysis.modules) == blocks * 16
    assert analysis.anima_modules == blocks * 16
    assert analysis.generation is not None and analysis.generation.blocks == blocks
    assert {r.block for r in analysis.modules} == set(range(blocks))
    assert analysis.is_plain and analysis.variants == ()


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_the_format_is_the_one_of_the_keys(tmp_path: Path, fmt: str) -> None:
    assert analyze(tmp_path, fmt=fmt).file_format == fmt


def test_kohya_modules_have_their_alpha_tensor_and_scale(tmp_path: Path) -> None:
    header = header_of(tmp_path, rank=2)
    analysis = analyze_lora(header, read_weights=False)
    row = row_of(analysis, BLOCK_MODULE)
    assert row is not None
    assert row.rank == 2 and row.alpha_source == "tensor"
    assert row.alpha == expected_alpha(header, BLOCK_MODULE)
    assert row.scale == pytest.approx(row.alpha / 2)
    assert (row.norm, row.energy, row.effective_rank_90, row.problem) == (None, None, None, None)


def test_peft_modules_have_no_alpha_so_it_is_the_rank_and_the_scale_is_one(tmp_path: Path) -> None:
    row = row_of(analyze(tmp_path, fmt="peft", rank=4), BLOCK_MODULE)
    assert row is not None
    assert (row.rank, row.alpha, row.alpha_source, row.scale) == (4, 4.0, "rank", 1.0)


def test_modules_are_sorted_into_groups(tmp_path: Path) -> None:
    analysis = analyze(tmp_path, extras=EXTRAS, text_encoder=True)
    groups = {r.module: r.group for r in analysis.modules}
    assert groups.get(BLOCK_MODULE) == "blocks"
    assert groups.get("blocks.3.cross_attn.k_proj") == "blocks"
    assert groups.get("blocks.3.mlp.layer1") == "blocks"
    assert groups.get(ADALN_MODULE) == "adaln"
    assert groups.get(LLM) == "llm_adapter"
    assert groups.get("llm_adapter.blocks.2.mlp.0") == "llm_adapter"
    assert groups.get("x_embedder.proj.1") == "other"
    assert groups.get("final_layer.linear") == "other"
    assert groups.get("model.layers.0.self_attn.q_proj") == "text_encoder"


def test_each_row_says_its_block_and_component(tmp_path: Path) -> None:
    analysis = analyze(tmp_path, extras=EXTRAS, text_encoder=True)
    block_row, adaln_row = row_of(analysis, BLOCK_MODULE), row_of(analysis, ADALN_MODULE)
    assert block_row is not None and adaln_row is not None
    assert (block_row.block, block_row.component) == (3, "self_attn")
    assert (adaln_row.block, adaln_row.component) == (3, "adaln")
    for module in (LLM, "x_embedder.proj.1", "model.layers.0.mlp.down_proj"):
        row = row_of(analysis, module)
        assert row is not None and (row.block, row.component) == (None, None)


def test_the_dit_rows_come_before_the_text_encoder_rows(tmp_path: Path) -> None:
    analysis = analyze(tmp_path, text_encoder=True)
    flags = [r.group == "text_encoder" for r in analysis.modules]
    assert flags == sorted(flags) and any(flags) and not all(flags)
    assert sum(flags) == 28 * 7


def test_the_groups_count_their_modules_and_ranks(tmp_path: Path) -> None:
    analysis = analyze(
        tmp_path,
        extras=EXTRAS,
        text_encoder=True,
        ranks={LLM: 5, "blocks.0.self_attn.q_proj": 7},
    )
    by_group = {g.group: g for g in analysis.groups}
    assert [g.group for g in analysis.groups] == [
        "blocks",
        "adaln",
        "llm_adapter",
        "other",
        "text_encoder",
    ]
    assert by_group["blocks"].modules == 28 * 10
    assert (by_group["blocks"].rank_min, by_group["blocks"].rank_max) == (2, 7)
    assert by_group["adaln"].modules == 28 * 6
    assert (by_group["llm_adapter"].modules, by_group["llm_adapter"].rank_max) == (2, 5)
    assert by_group["other"].modules == 2
    assert by_group["text_encoder"].modules == 28 * 7


def test_groups_without_modules_are_not_listed(tmp_path: Path) -> None:
    analysis = analyze(tmp_path, modules="standard")
    assert [g.group for g in analysis.groups] == ["blocks"]


def test_rank_counts_min_median_and_max(tmp_path: Path) -> None:
    ranks = {
        "blocks.0.self_attn.q_proj": 4,
        "blocks.0.self_attn.k_proj": 4,
        "blocks.0.self_attn.v_proj": 8,
    }
    analysis = analyze(tmp_path, modules="standard", blocks=1, rank=2, ranks=ranks)
    distribution = analysis.ranks
    assert distribution is not None
    assert [(c.rank, c.modules) for c in distribution.counts] == [(2, 7), (4, 2), (8, 1)]
    assert (distribution.minimum, distribution.maximum) == (2, 8)
    assert distribution.median == 2.0


def test_the_median_of_an_even_number_of_modules_is_the_mean_of_the_middle_two(
    tmp_path: Path,
) -> None:
    five = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "cross_attn.q_proj")
    ranks = {f"blocks.0.{p}": 6 for p in (*five, "mlp.layer1")}
    analysis = analyze(tmp_path, modules="standard", blocks=1, rank=2, ranks=ranks)
    assert analysis.ranks is not None and analysis.ranks.median == 4.0  # (2 + 6) / 2


def test_the_median_of_an_odd_number_of_modules_is_the_middle_one(tmp_path: Path) -> None:
    ranks = {LLM: 9, "blocks.0.mlp.layer1": 6}
    analysis = analyze(
        tmp_path, modules="standard", blocks=1, extras={LLM: EXTRAS[LLM]}, ranks=ranks
    )
    assert len(analysis.modules) == 11
    assert analysis.ranks is not None and analysis.ranks.median == 2.0
    assert analysis.ranks.maximum == 9


def test_declared_dimension_and_alpha_that_agree_with_the_modules(tmp_path: Path) -> None:
    analysis = analyze(
        tmp_path, fmt="peft", rank=4, metadata={"ss_network_dim": "4", "ss_network_alpha": "4"}
    )
    network = analysis.network
    assert network is not None
    assert (network.dim_declared, network.dim_matches, network.dim_unreadable) == (4, True, False)
    assert (network.alpha_declared, network.alpha_matches) == (4.0, True)
    assert (network.alpha_min, network.alpha_max) == (4.0, 4.0)
    assert analysis.findings == ()


def test_a_declared_dimension_that_differs_is_a_finding(tmp_path: Path) -> None:
    analysis = analyze(tmp_path, fmt="peft", rank=4, metadata={"ss_network_dim": "16"})
    assert analysis.network is not None
    assert analysis.network.dim_declared == 16 and analysis.network.dim_matches is False
    finding = next((f for f in analysis.findings if f.code is Code.DIM_METADATA_DISAGREES), None)
    assert finding is not None
    assert "ss_network_dim 16" in finding.message and "rank 4" in finding.message
    assert finding.reliability is Reliability.CERTAIN


def test_a_declared_alpha_that_differs_reuses_the_existing_finding(tmp_path: Path) -> None:
    analysis = analyze(tmp_path, rank=2, metadata={"ss_network_alpha": "64"})
    assert analysis.network is not None
    assert analysis.network.alpha_declared == 64.0 and analysis.network.alpha_matches is False
    finding = next((f for f in analysis.findings if f.code is Code.ALPHA_METADATA_DISAGREES), None)
    assert finding is not None and "ss_network_alpha 64" in finding.message


def test_declared_values_that_are_not_numbers_are_reported_without_a_finding(
    tmp_path: Path,
) -> None:
    analysis = analyze(
        tmp_path, rank=2, metadata={"ss_network_dim": "many", "ss_network_alpha": "half"}
    )
    network = analysis.network
    assert network is not None
    assert (network.dim_declared, network.dim_unreadable, network.dim_matches) == (None, True, None)
    assert (network.alpha_declared, network.alpha_unreadable, network.alpha_matches) == (
        None,
        True,
        None,
    )
    assert analysis.findings == ()


def test_without_declared_values_nothing_is_compared(tmp_path: Path) -> None:
    analysis = analyze(tmp_path, fmt="peft", rank=3)
    network = analysis.network
    assert network is not None
    assert (network.dim_declared, network.dim_unreadable, network.dim_matches) == (
        None,
        False,
        None,
    )
    assert (network.alpha_declared, network.alpha_unreadable, network.alpha_matches) == (
        None,
        False,
        None,
    )


def test_the_applied_alphas_are_summarized(tmp_path: Path) -> None:
    header = header_of(tmp_path, modules="standard", blocks=1)
    analysis = analyze_lora(header, read_weights=False)
    alphas = [r.alpha for r in analysis.modules]
    assert analysis.network is not None
    assert (analysis.network.alpha_min, analysis.network.alpha_max) == (min(alphas), max(alphas))
    assert min(alphas) < max(alphas)


def test_a_lora_without_a_stamp_has_a_guessed_generation_that_is_flagged(tmp_path: Path) -> None:
    generation = analyze(tmp_path, blocks=40).generation
    assert generation is not None
    assert (generation.blocks, generation.how, generation.flagged) == (40, "guess", True)
    assert generation.label == "Anima-2.9B"
    assert generation.reliability is Reliability.TO_VERIFY
    assert generation.notes and "40" in generation.notes[0]


def test_a_given_generation_is_not_flagged(tmp_path: Path) -> None:
    generation = analyze(tmp_path, blocks=28, source_blocks=40).generation
    assert generation is not None
    assert (generation.blocks, generation.how, generation.flagged) == (40, "given", False)
    assert generation.notes == () and generation.reliability is Reliability.CERTAIN


def test_a_given_generation_below_what_the_blocks_need_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidSourceGeneration):
        analyze(tmp_path, blocks=40, source_blocks=28)


def test_the_stamp_of_a_remapped_file_decides_the_generation_and_is_flagged(
    tmp_path: Path,
) -> None:
    stamp = {FROM_KEY: "28", TO_KEY: "40"}
    generation = analyze(tmp_path, blocks=28, metadata=stamp).generation
    assert generation is not None
    assert (generation.blocks, generation.how, generation.flagged) == (40, "stamp", True)
    assert generation.reliability is Reliability.PROBABLE
    assert generation.notes


def test_an_unreadable_stamp_is_ignored_and_said(tmp_path: Path) -> None:
    generation = analyze(tmp_path, blocks=28, metadata={TO_KEY: "forty"}).generation
    assert generation is not None
    assert (generation.blocks, generation.how) == (28, "guess")
    assert any("stamp" in note for note in generation.notes)


def test_the_block_count_of_the_heatmap_follows_the_generation_given(tmp_path: Path) -> None:
    generation = analyze(tmp_path, blocks=28, source_blocks=52).generation
    assert generation is not None and generation.blocks == 52


def test_no_modules_give_no_rank_distribution() -> None:
    assert rank_distribution(()) is None


def test_the_dimension_finding_mentions_per_module_ranks_when_network_args_are_present(
    tmp_path: Path,
) -> None:
    plain = analyze(tmp_path, fmt="peft", rank=4, metadata={"ss_network_dim": "16"})
    args = analyze(
        tmp_path,
        fmt="peft",
        rank=4,
        metadata={"ss_network_dim": "16", "ss_network_args": "{'rank_dropout': 0.1}"},
    )

    def text(analysis: LoraAnalysis) -> str:
        return next(f.message for f in analysis.findings if f.code is Code.DIM_METADATA_DISAGREES)

    note = "if the training used different ranks per module (see ss_network_args), this is expected"
    assert note not in text(plain)
    assert note in text(args)
