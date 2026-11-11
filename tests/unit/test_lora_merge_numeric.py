"""The numeric properties of a LoRA merge, against the dense float64 updates of the files."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import read_header
from anima_merger.core.lora_format import parse_lora
from anima_merger.core.lora_merge_result import ENERGY_WARNING_THRESHOLD
from anima_merger.core.precision import Precision
from anima_merger.core.weights import BlockWeights
from tests.unit.conversion_helpers import reference_tensors
from tests.unit.lora_merge_helpers import (
    assert_updates_close,
    dense_updates,
    entry,
    expected_sum,
    make_lora,
    merge,
    module_ranks,
)


@pytest.fixture
def three(tmp_path: Path) -> tuple[Path, Path, Path]:
    return (
        make_lora(tmp_path, "a.safetensors", rank=2, alpha=1.0, seed=1),
        make_lora(tmp_path, "b.safetensors", rank=3, alpha=6.0, seed=2),
        make_lora(tmp_path, "c.safetensors", rank=1, seed=3),
    )


def test_concat_of_two_loras_is_the_sum_of_the_weighted_updates(
    tmp_path: Path, three: tuple[Path, Path, Path]
) -> None:
    a, b, _ = three
    result, out = merge(tmp_path, [entry(a, 0.7), entry(b, -0.3)])
    assert_updates_close(dense_updates(out), expected_sum([(a, 0.7), (b, -0.3)]))
    assert set(module_ranks(out).values()) == {5}
    assert result.energy is None and result.recipe.mode == "concat"


def test_concat_of_three_loras_with_different_ranks_and_alphas(
    tmp_path: Path, three: tuple[Path, Path, Path]
) -> None:
    a, b, c = three
    _, out = merge(tmp_path, [entry(a, 1.0), entry(b, 0.5), entry(c, 2.0)])
    assert_updates_close(dense_updates(out), expected_sum([(a, 1.0), (b, 0.5), (c, 2.0)]))
    assert set(module_ranks(out).values()) == {6}


def test_a_lora_merged_with_itself_at_minus_one_gives_a_zero_update(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2)
    result, out = merge(tmp_path, [entry(a, 1.0), entry(a, -1.0)])
    for update in dense_updates(out).values():
        assert float(update.abs().max()) < 1e-6
    assert any("given 2 times" in text for text in result.warnings)  # a warning, not an error


def test_one_lora_can_be_scaled_and_inverted(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2, alpha=1.0)
    _, scaled = merge(tmp_path, [entry(a, 2.5)], name="scaled.safetensors")
    _, inverted = merge(tmp_path, [entry(a, -1.0)], name="inverted.safetensors")
    assert_updates_close(dense_updates(scaled), expected_sum([(a, 2.5)]))
    assert_updates_close(dense_updates(inverted), expected_sum([(a, -1.0)]))
    assert set(module_ranks(scaled).values()) == {2}  # one LoRA keeps its rank


def test_the_alpha_of_the_output_is_its_rank(tmp_path: Path) -> None:
    from tests.unit.conversion_helpers import reference_tensors

    a = make_lora(tmp_path, "a.safetensors", rank=2, alpha=1.0)
    b = make_lora(tmp_path, "b.safetensors", rank=3, seed=2)
    _, out = merge(tmp_path, [entry(a), entry(b)])
    tensors = reference_tensors(out)
    alphas = {key: float(value) for key, value in tensors.items() if key.endswith(".alpha")}
    assert alphas and set(alphas.values()) == {5.0}
    assert all(tensors[key].dtype == torch.float32 for key in alphas)


def test_a_zero_weight_contribution_is_removed_and_its_tensors_are_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.lora_delta import read_factors as real

    a = make_lora(tmp_path, "a.safetensors", rank=2)
    b = make_lora(tmp_path, "b.safetensors", rank=3, seed=2)
    weights = BlockWeights(build_profile(GENERATIONS[28])).with_block(4, 0.0)
    read: list[tuple[Path, str]] = []

    def spy(reader: object, source: object, module: object) -> object:
        read.append((source.parsed.path, module.down_key))  # type: ignore[attr-defined]
        return real(reader, source, module)  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.core.lora_merge_tensors.read_factors", spy)
    result, out = merge(tmp_path, [entry(a, 1.0, weights), entry(b, 0.0)])
    want = expected_sum([(a, 1.0)])
    want = {m: u for m, u in want.items() if not m.startswith("blocks.4.")}
    assert_updates_close(dense_updates(out), want)
    assert read and all(path == a for path, _ in read)  # the tensors of b were never read
    assert not any("blocks_4_" in key for _, key in read)  # nor those of the block at weight 0
    assert result.stats.skipped_weight_zero == 10 + 280


@pytest.mark.parametrize("rank", [5, 8])
def test_svd_at_full_rank_equals_concat(tmp_path: Path, rank: int) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2, seed=1)
    b = make_lora(tmp_path, "b.safetensors", rank=3, alpha=1.5, seed=2)
    entries = [entry(a, 0.8), entry(b, -0.6)]
    _, concat = merge(tmp_path, entries, name="concat.safetensors")
    result, svd = merge(tmp_path, entries, name="svd.safetensors", mode="svd", rank=rank)
    assert_updates_close(dense_updates(svd), dense_updates(concat), rtol=1e-4)
    assert result.energy is not None
    assert result.energy.share == pytest.approx(1.0, abs=1e-6)
    assert result.recipe.energy_kept == pytest.approx(1.0, abs=1e-6)
    assert not result.energy.low
    assert not any("energy" in text for text in result.warnings)


def test_svd_at_a_lower_rank_reports_the_energy_of_the_full_update(
    tmp_path: Path,
) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=3, seed=1)
    b = make_lora(tmp_path, "b.safetensors", rank=3, seed=2)
    result, out = merge(tmp_path, [entry(a, 1.0), entry(b, 0.5)], mode="svd", rank=2)
    assert result.energy is not None
    full = expected_sum([(a, 1.0), (b, 0.5)])
    got = dense_updates(out)
    kept = total = 0.0
    for item in result.energy.modules:
        singular = torch.linalg.svdvals(full[item.module])
        want_kept = float((singular[: item.rank] ** 2).sum())
        want_total = float((singular**2).sum())
        assert item.kept == pytest.approx(want_kept, rel=1e-4)
        assert item.total == pytest.approx(want_total, rel=1e-4)
        error = float((got[item.module] - full[item.module]).norm() ** 2)
        assert error == pytest.approx(want_total - want_kept, rel=1e-3, abs=1e-9)
        kept += want_kept
        total += want_total
    assert result.energy.share == pytest.approx(kept / total, rel=1e-4)
    assert result.recipe.energy_kept == pytest.approx(kept / total, abs=1e-6)
    assert set(module_ranks(out).values()) == {2}
    assert result.stats.truncated == len(result.energy.modules)


def test_a_module_below_the_energy_threshold_gets_a_warning(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=4, seed=1)
    b = make_lora(tmp_path, "b.safetensors", rank=4, seed=2)
    result, _ = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank=1)
    assert result.energy is not None and result.energy.low
    assert all(item.share < ENERGY_WARNING_THRESHOLD for item in result.energy.low)
    shares = [item.share for item in result.energy.low]
    assert shares == sorted(shares)  # the weakest first
    text = next(t for t in result.warnings if "less than 90%" in t)
    assert "to verify on Anima" in text and "concat mode" in text and "rank 1" in text


def test_a_module_in_one_lora_only_keeps_its_rank_and_update(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2)
    b = make_lora(tmp_path, "b.safetensors", rank=3, modules="with_adaln", seed=2)
    _, out = merge(tmp_path, [entry(a), entry(b, 2.0)])
    ranks = module_ranks(out)
    assert ranks["blocks.0.adaln_modulation_mlp.2"] == 3
    assert ranks["blocks.0.mlp.layer1"] == 5
    assert_updates_close(dense_updates(out), expected_sum([(a, 1.0), (b, 2.0)]))


def test_the_text_encoder_part_is_merged_with_the_strengths(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", text_encoder=True, seed=1)
    b = make_lora(tmp_path, "b.safetensors", text_encoder=True, rank=3, seed=2)
    result, out = merge(tmp_path, [entry(a, 1.0), entry(b, 0.5)])
    assert_updates_close(dense_updates(out), expected_sum([(a, 1.0), (b, 0.5)]))
    parsed = parse_lora(read_header(out), build_profile(GENERATIONS[28]))
    assert len(parsed.text_encoder_modules) == 196
    assert result.text_encoder_unverified == 196
    assert any("no loader was verified" in text for text in result.warnings)


def test_the_text_encoder_part_can_be_left_out(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", text_encoder=True)
    result, out = merge(tmp_path, [entry(a)], include_text_encoder=False)
    parsed = parse_lora(read_header(out), build_profile(GENERATIONS[28]))
    assert not parsed.text_encoder_modules and parsed.modules
    assert result.text_encoder_unverified == 0
    assert result.stats.text_encoder_left_out == 196
    assert any("asked to leave out" in text for text in result.warnings)
    assert result.recipe.include_text_encoder is False


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_both_output_formats_are_read_back_by_the_parser(tmp_path: Path, fmt: str) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2, alpha=1.0)
    b = make_lora(tmp_path, "b.safetensors", rank=3, fmt="peft", seed=2)
    _, out = merge(tmp_path, [entry(a), entry(b, 0.5)], file_format=fmt)
    parsed = parse_lora(read_header(out), build_profile(GENERATIONS[28]))
    assert parsed.file_format == fmt
    assert len(parsed.modules) == 280
    assert all(m.rank == 5 and m.scale == 1.0 for m in parsed.modules)
    assert_updates_close(dense_updates(out), expected_sum([(a, 1.0), (b, 0.5)]))


@pytest.mark.parametrize(
    ("option", "dtype"),
    [
        (Precision.FP32, "F32"),
        (Precision.BF16, "BF16"),
        (Precision.FP16, "F16"),
        (None, "BF16"),
    ],
)
def test_the_output_precision(tmp_path: Path, option: Precision | None, dtype: str) -> None:
    a = make_lora(tmp_path, "a.safetensors", dtype="BF16")
    b = make_lora(tmp_path, "b.safetensors", seed=2)
    _, out = merge(tmp_path, [entry(a), entry(b)], precision=option)
    header = read_header(out)
    weights = {i.dtype for key, i in header.tensors.items() if not key.endswith(".alpha")}
    assert weights == {dtype}
    tolerance = {"F32": 1e-5, "F16": 2e-3, "BF16": 2e-2}[dtype]
    assert_updates_close(dense_updates(out), expected_sum([(a, 1.0), (b, 1.0)]), rtol=tolerance * 3)


def test_a_precision_that_loses_values_is_reported(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    result, _ = merge(tmp_path, [entry(a, 1e-9)], precision=Precision.FP16)
    assert any("rounded to zero" in text for text in result.warnings)


def test_a_lora_of_a_smaller_generation_is_remapped_in_memory_like_the_remap_command(
    tmp_path: Path,
) -> None:
    from anima_merger.core.remap_lora import remap_lora

    small = make_lora(tmp_path, "small.safetensors", blocks=28, rank=2, seed=1)
    big = make_lora(tmp_path, "big.safetensors", blocks=40, rank=3, seed=2)
    result, direct = merge(tmp_path, [entry(small, 0.8), entry(big)], name="direct.safetensors")
    remapped = tmp_path / "remapped.safetensors"
    remap_lora(read_header(small), remapped, 40, protected=[small])
    _, via_file = merge(tmp_path, [entry(remapped, 0.8), entry(big)], name="via.safetensors")
    assert_updates_close(dense_updates(direct, 40), dense_updates(via_file, 40), rtol=1e-6)
    assert result.recipe.target_blocks == 40
    assert [lora.source_blocks for lora in result.recipe.loras] == [28, 40]
    assert any("remapped to 40 for this merge" in text for text in result.warnings)
    parsed = parse_lora(read_header(direct), build_profile(GENERATIONS[40]))
    assert len(parsed.modules) == 400


def test_a_generation_that_is_only_a_guess_is_flagged_as_remap_does(tmp_path: Path) -> None:
    small = make_lora(tmp_path, "small.safetensors", blocks=28)
    big = make_lora(tmp_path, "big.safetensors", blocks=40, seed=2)
    result, _ = merge(tmp_path, [entry(small), entry(big)])
    text = next(t for t in result.warnings if "remapped to 40" in t)
    assert "a guess from its blocks" in text and "source_blocks" in text
    assert result.recipe.loras[0].source_assumed is True
    given, _ = merge(
        tmp_path, [entry(small, source_blocks=28), entry(big)], name="given.safetensors"
    )
    assert given.recipe.loras[0].source_assumed is False


def test_a_turbo_lora_gets_the_turbo_warning(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "style-turbo.safetensors")
    result, _ = merge(tmp_path, [entry(a)])
    assert any("Turbo" in text for text in result.warnings)


def test_modules_outside_the_main_blocks_are_reported_as_unverified(tmp_path: Path) -> None:
    from tests.unit.test_lora_apply_check import _adapter_lora

    path = _adapter_lora(tmp_path / "adapter.safetensors")
    result, out = merge(tmp_path, [entry(path)])
    assert result.stats.modules == 2
    text = next(t for t in result.warnings if "outside the main blocks" in t)
    assert "llm_adapter" in text and "1 module" in text
    assert any("llm_adapter_out_proj" in key for key in reference_tensors(out))


def test_svd_with_a_lora_remapped_in_memory(tmp_path: Path) -> None:
    small = make_lora(tmp_path, "small.safetensors", blocks=28, rank=2, seed=1)
    big = make_lora(tmp_path, "big.safetensors", blocks=40, rank=3, seed=2)
    entries = [entry(small, 0.8), entry(big, -0.6)]
    _, concat = merge(tmp_path, entries, name="concat.safetensors")
    result, svd = merge(tmp_path, entries, name="svd.safetensors", mode="svd", rank=5)
    assert_updates_close(dense_updates(svd, 40), dense_updates(concat, 40), rtol=1e-4)
    assert result.energy is not None and result.energy.share == pytest.approx(1.0, abs=1e-6)
    lower, out = merge(tmp_path, entries, name="low.safetensors", mode="svd", rank=2)
    assert lower.energy is not None and len(lower.energy.modules) == 400
    assert set(module_ranks(out, 40).values()) == {2}


def test_svd_with_the_text_encoder_part(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", text_encoder=True, rank=2, seed=1)
    b = make_lora(tmp_path, "b.safetensors", text_encoder=True, rank=3, seed=2)
    entries = [entry(a, 1.0), entry(b, 0.5)]
    result, out = merge(tmp_path, entries, mode="svd", rank=5)
    assert_updates_close(dense_updates(out), expected_sum([(a, 1.0), (b, 0.5)]), rtol=1e-4)
    assert result.text_encoder_unverified == 196
    assert result.energy is not None and len(result.energy.modules) == 280 + 196
    lower, _ = merge(tmp_path, entries, name="low.safetensors", mode="svd", rank=1)
    assert lower.energy is not None
    assert any(item.module.startswith("model.layers.") for item in lower.energy.low)


def test_a_sum_that_nearly_cancels_is_not_reported_as_a_loss(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=3, seed=1)
    result, _ = merge(tmp_path, [entry(a, 1.0), entry(a, -1.0 + 1e-7)], mode="svd", rank=1)
    assert result.energy is not None
    assert not result.energy.low and result.energy.share == pytest.approx(1.0)
    assert not any("less than" in text for text in result.warnings)


def test_the_energy_warning_says_the_loss_is_on_the_float32_factors(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=4, seed=1)
    b = make_lora(tmp_path, "b.safetensors", rank=4, seed=2)
    result, _ = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank=1, precision=Precision.BF16)
    text = next(t for t in result.warnings if "less than 90%" in t)
    assert "float32" in text and "before the rounding" in text and "bf16 or fp16" in text


def test_one_module_at_a_time_is_read_between_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.lora_delta import read_factors as real_read
    from anima_merger.core.precision import encode_tensor as real_encode

    events: list[str] = []

    def read(*args: object) -> object:
        events.append("read")
        return real_read(*args)  # type: ignore[arg-type]

    def encode(*args: object, **kwargs: object) -> object:
        events.append("encode")
        return real_encode(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.core.lora_merge_tensors.read_factors", read)
    monkeypatch.setattr("anima_merger.core.lora_merge_tensors.encode_tensor", encode)
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2)
    merge(tmp_path, [entry(a), entry(b)], hash_sources=False)
    # per module: the factors of both LoRAs, then its down and up; never a module ahead
    assert events == ["read", "read", "encode", "encode"] * 280
