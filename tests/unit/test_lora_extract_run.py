"""Running a LoRA extraction: files, check, cancel, progress, sources, destinations, metadata."""

import os
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.cli import main
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_extract import check_lora_extract
from anima_merger.core.lora_extract_errors import NothingToExtract
from anima_merger.core.lora_extract_request import ExtractGroup
from anima_merger.core.lora_extract_result import LoraExtractResult
from anima_merger.core.lora_rank_rules import RankMethod
from anima_merger.core.precision import Precision
from anima_merger.core.recipe import RECIPE_KEY, read_any_recipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.core.safety_types import Code, Level
from tests.unit.bake_helpers import retyped
from tests.unit.conversion_helpers import names_in_dir, reference_tensors
from tests.unit.lora_extract_helpers import (
    WIDE_DIMS,
    extract,
    fixed,
    full_rank,
    low_rank,
    make_base,
    module_keys,
    pair,
    request_for,
    rule,
    with_connector,
)
from tests.unit.lora_merge_helpers import module_ranks


def test_the_result_names_the_file_and_has_no_partial_left(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    result, out = extract(tmp_path, base, tuned)
    assert isinstance(result, LoraExtractResult) and result.path == out
    assert not [n for n in names_in_dir(tmp_path) if n.endswith(".partial")]
    assert read_header(out).tensors


def test_the_sources_are_never_changed(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    before = (base.read_bytes(), tuned.read_bytes())
    extract(tmp_path, base, tuned)
    extract(tmp_path, base, tuned, rule(RankMethod.SV_FRO, 0.9), name="dyn.safetensors")
    assert (base.read_bytes(), tuned.read_bytes()) == before


@pytest.mark.parametrize("rule_", [fixed(3), rule(RankMethod.SV_FRO, 0.9)])
def test_progress_ends_at_the_total_and_never_goes_back(tmp_path: Path, rule_: Any) -> None:
    base, tuned = pair(tmp_path)
    calls: list[tuple[int, int]] = []
    extract(tmp_path, base, tuned, rule_, progress=lambda d, t: calls.append((d, t)))
    assert calls and calls[-1][0] == calls[-1][1]
    assert len({total for _, total in calls}) == 1
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)


@pytest.mark.parametrize("rule_", [fixed(3), rule(RankMethod.SV_FRO, 0.9)])
def test_cancel_in_the_middle_leaves_nothing(tmp_path: Path, rule_: Any) -> None:
    base, tuned = pair(tmp_path)
    seen = {"calls": 0}

    def cancel() -> bool:
        seen["calls"] += 1
        return seen["calls"] > 300

    before = set(names_in_dir(tmp_path))
    with pytest.raises(Cancelled):
        extract(tmp_path, base, tuned, rule_, cancel=cancel)
    assert set(names_in_dir(tmp_path)) == before


def test_cancel_while_hashing_or_measuring_leaves_nothing(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    before = set(names_in_dir(tmp_path))
    with pytest.raises(Cancelled):
        extract(tmp_path, base, tuned, cancel=lambda: True)
    with pytest.raises(Cancelled):
        extract(tmp_path, base, tuned, cancel=lambda: True, hash_sources=False)
    assert set(names_in_dir(tmp_path)) == before


@pytest.mark.parametrize("victim", ["base", "tuned"])
def test_a_source_that_changes_during_the_run_publishes_nothing(
    tmp_path: Path, victim: str
) -> None:
    base, tuned = pair(tmp_path)
    target = {"base": base, "tuned": tuned}[victim]
    touched = {"done": False}

    def progress(done: int, total: int) -> None:
        if not touched["done"] and done > total * 0.9:
            touched["done"] = True
            info = target.stat()
            os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))

    before = set(names_in_dir(tmp_path))
    with pytest.raises(FileChanged):
        extract(tmp_path, base, tuned, progress=progress)
    assert touched["done"] and set(names_in_dir(tmp_path)) == before


def test_the_destination_cannot_be_a_source_or_protected(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    keep = tmp_path / "keep.safetensors"
    keep.write_bytes(b"keep")
    before = (base.read_bytes(), tuned.read_bytes())
    for name in ("base.safetensors", "tuned.safetensors"):
        with pytest.raises(SafeWriteError, match="input"):
            extract(tmp_path, base, tuned, name=name)
    with pytest.raises(SafeWriteError):
        extract(tmp_path, base, tuned, name="keep.safetensors", protected=[keep])
    assert keep.read_bytes() == b"keep" and (base.read_bytes(), tuned.read_bytes()) == before


def test_an_existing_destination_and_a_bad_name_are_refused(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    (tmp_path / "out.safetensors").write_bytes(b"old")
    with pytest.raises(SafeWriteError):
        extract(tmp_path, base, tuned)
    assert (tmp_path / "out.safetensors").read_bytes() == b"old"
    with pytest.raises(SafeWriteError):
        extract(tmp_path, base, tuned, name="out.bin")


def test_identical_modules_are_skipped_counted_and_reported(tmp_path: Path) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor | None:
        return None if index % 4 == 0 else full_rank(shape, seed=index)

    base, tuned = pair(tmp_path, delta=delta)
    result, out = extract(tmp_path, base, tuned, fixed(3))
    assert result.summary.candidates == 280
    assert result.summary.identical == 70 and result.summary.extracted == 210
    assert len(module_ranks(out, 28)) == 210
    assert "blocks.0.self_attn.q_proj" not in module_ranks(out, 28)
    assert any("70 of 280 modules" in text and "identical" in text for text in result.warnings)


def test_nothing_is_written_when_the_two_checkpoints_are_the_same_in_every_module(
    tmp_path: Path,
) -> None:
    base, tuned = pair(tmp_path, delta=lambda key, shape, index: None)
    before = set(names_in_dir(tmp_path))
    with pytest.raises(NothingToExtract):
        extract(tmp_path, base, tuned)
    assert set(names_in_dir(tmp_path)) == before


def test_a_tensor_in_one_checkpoint_only_is_a_warning_and_is_not_extracted(
    tmp_path: Path,
) -> None:
    plain = make_base(tmp_path, "plain.safetensors", blocks=52, seed=3)
    connector = with_connector(plain, tmp_path / "connector.safetensors")
    check = check_lora_extract(request_for(plain, connector, fixed(2)))
    (finding,) = [f for f in check.report.warnings if f.code is Code.EXTRACT_UNMATCHED_TENSORS]
    assert "6 tensors" in finding.message and "only one" in finding.message
    assert "Semantic Connector" in finding.message
    assert not check.report.has_errors
    reverse = check_lora_extract(request_for(connector, plain, fixed(2)))
    assert Code.EXTRACT_UNMATCHED_TENSORS in {f.code for f in reverse.report.warnings}


def test_the_same_file_twice_is_an_error_finding_with_the_advice(tmp_path: Path) -> None:
    base, _ = pair(tmp_path)
    check = check_lora_extract(request_for(base, base))
    (found,) = check.report.errors
    assert found.code.value == "extract_same_file" and "two different files" in found.message


def test_adaln_and_llm_adapter_are_extracted_on_request(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    _, plain = extract(tmp_path, base, tuned, fixed(2), name="plain.safetensors")
    names = set(reference_tensors(plain))
    assert not any("adaln" in n or "llm_adapter" in n for n in names)
    assert len(names) == 280 * 3
    # the difference of these groups is in the tuned file only if it was given: it is identical
    # there, so they are counted as identical, not written
    result, out = extract(
        tmp_path,
        base,
        tuned,
        fixed(2),
        name="more.safetensors",
        include={ExtractGroup.ATTN_MLP, ExtractGroup.ADALN, ExtractGroup.LLM_ADAPTER},
    )
    assert result.summary.candidates == 280 + 168 + 61
    assert result.summary.identical == 168 + 61 and result.summary.extracted == 280
    assert set(reference_tensors(out)) == names


def test_adaln_and_llm_adapter_modules_with_a_difference_are_written(tmp_path: Path) -> None:
    from tests.unit.lora_extract_helpers import shape_of, tuned_copy

    base = make_base(tmp_path)
    keys = [
        "blocks.3.adaln_modulation_mlp.2.weight",
        "llm_adapter.blocks.1.self_attn.q_proj.weight",
    ]
    tuned = tuned_copy(
        base,
        tmp_path / "tuned.safetensors",
        {key: full_rank(shape_of(base, key), seed=5) for key in keys},
    )
    result, out = extract(
        tmp_path,
        base,
        tuned,
        fixed(2),
        include={ExtractGroup.ADALN, ExtractGroup.LLM_ADAPTER},
    )
    written = {n for n in reference_tensors(out) if n.endswith(".lora_up.weight")}
    assert written == {
        "lora_unet_blocks_3_adaln_modulation_mlp_2.lora_up.weight",
        "lora_unet_llm_adapter_blocks_1_self_attn_q_proj.lora_up.weight",
    }
    assert result.summary.extracted == 2


def test_the_peft_format_has_the_peft_names_and_no_alpha(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    _, out = extract(tmp_path, base, tuned, fixed(2), file_format="peft")
    names = set(reference_tensors(out))
    assert "diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight" in names
    assert not any(n.endswith(".alpha") for n in names) and len(names) == 280 * 2
    _, kohya = extract(tmp_path, base, tuned, fixed(2), name="k.safetensors")
    assert module_ranks(out, 28) == module_ranks(kohya, 28)


def test_alpha_is_the_rank_in_the_kohya_format(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    _, out = extract(tmp_path, base, tuned, fixed(3))
    tensors = reference_tensors(out)
    assert float(tensors["lora_unet_blocks_0_self_attn_q_proj.alpha"]) == 3.0
    assert float(tensors["lora_unet_blocks_0_cross_attn_k_proj.alpha"]) == 3.0  # 8 x 5, rank 3


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [
        (None, torch.float32),
        (Precision.FP32, torch.float32),
        (Precision.BF16, torch.bfloat16),
        (Precision.FP16, torch.float16),
    ],
)
def test_the_precision_is_kept_or_chosen(
    tmp_path: Path, precision: Precision | None, dtype: torch.dtype
) -> None:
    base, tuned = pair(tmp_path)
    _, out = extract(tmp_path, base, tuned, fixed(2), precision=precision)
    tensors = reference_tensors(out)
    assert tensors["lora_unet_blocks_0_self_attn_q_proj.lora_up.weight"].dtype == dtype
    assert tensors["lora_unet_blocks_0_self_attn_q_proj.alpha"].dtype == torch.float32


def test_a_stored_bf16_checkpoint_gives_a_bf16_lora_by_default(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path, dtype="BF16")
    result, out = extract(tmp_path, base, tuned, fixed(2))
    assert reference_tensors(out)["lora_unet_blocks_0_self_attn_q_proj.lora_up.weight"].dtype == (
        torch.bfloat16
    )
    assert result.recipe.precision == "keep"


def test_mixed_stored_types_are_reported_with_the_one_used(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    mixed = retyped(
        tuned, tmp_path / "mixed.safetensors", {"net.blocks.1.mlp.layer1.weight": "F64"}
    )
    result, _ = extract(tmp_path, base, mixed, fixed(2))
    assert any("F32, F64" in text and "fp32" in text for text in result.warnings)


def test_a_value_too_small_for_the_precision_is_reported(tmp_path: Path) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor:
        return full_rank(shape, seed=index, scale=1e-30)

    base, tuned = pair(
        tmp_path, delta=delta, values="zeros"
    )  # a difference of 1e-30 shows in float32
    result, _ = extract(tmp_path, base, tuned, fixed(2), precision=Precision.FP16)
    assert any("rounded to zero" in text for text in result.warnings)
    assert result.modules[0].change is None and result.summary.blocks == ()  # A is all zeros


def test_the_recipe_is_stored_and_read_back_with_hashes_and_energy(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path, prefix="net.", tuned_prefix="model.diffusion_model.")
    result, out = extract(tmp_path, base, tuned, rule(RankMethod.SV_FRO, 0.9, 8))
    stored = read_any_recipe(read_header(out))
    assert isinstance(stored, LoraExtractRecipe) and stored == result.recipe
    assert stored.schema_version == 4 and stored.operation == "lora_extract"
    assert (stored.base.file_name, stored.tuned.file_name) == (
        "base.safetensors",
        "tuned.safetensors",
    )
    assert (stored.base.prefix, stored.tuned.prefix) == ("net.", "model.diffusion_model.")
    assert stored.base.block_count == stored.tuned.block_count == 28
    assert stored.base.sha256 is not None and len(stored.base.sha256) == 64
    assert stored.tuned.sha256 is not None and stored.tuned.sha256 != stored.base.sha256
    assert stored.groups == ("attn_mlp",)
    assert stored.rank_rule == rule(RankMethod.SV_FRO, 0.9, 8)
    assert stored.energy_kept is not None and 0.0 < stored.energy_kept <= 1.0
    assert (stored.file_format, stored.precision) == ("kohya", "keep")
    assert str(tmp_path) not in read_header(out).metadata[RECIPE_KEY]  # file names only


def test_hashing_can_be_turned_off(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    result, _ = extract(tmp_path, base, tuned, hash_sources=False)
    assert (result.recipe.base.sha256, result.recipe.tuned.sha256) == (None, None)


def test_the_recipe_command_shows_the_extraction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, tuned = pair(tmp_path)
    _, out = extract(tmp_path, base, tuned, fixed(3))
    assert main(["recipe", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Operation: LoRA extraction" in text and "Base (A): base.safetensors" in text
    assert "Rank: fixed rank 3; energy kept" in text and "recipe schema 4" in text


def test_the_metadata_is_the_recipe_and_the_rank_only_when_every_module_has_it(
    tmp_path: Path,
) -> None:
    base, tuned = pair(tmp_path, dims=WIDE_DIMS)
    _, same = extract(tmp_path, base, tuned, fixed(4), name="same.safetensors")
    metadata = dict(read_header(same).metadata)
    assert metadata["ss_network_dim"] == metadata["ss_network_alpha"] == "4"
    assert set(metadata) == {RECIPE_KEY, "ss_network_dim", "ss_network_alpha"}
    small = tmp_path / "small"
    small.mkdir()
    small_base, small_tuned = pair(small)
    _, differ = extract(small, small_base, small_tuned, fixed(6), name="differ.safetensors")
    assert set(read_header(differ).metadata) == {RECIPE_KEY}  # 8 x 5 modules cap the rank at 5


def test_the_energy_warning_names_the_weakest_module_and_says_what_is_measured(
    tmp_path: Path,
) -> None:
    base, tuned = pair(tmp_path)  # full-rank random differences: rank 1 keeps little
    result, _ = extract(tmp_path, base, tuned, fixed(1))
    (text,) = [w for w in result.warnings if "less than 90%" in w]
    assert "to verify on Anima" in text and "certain" in text
    assert result.summary.weakest[0].module in text
    assert "280 modules keep" in text
    full, _ = extract(tmp_path, base, tuned, fixed(4096), name="full.safetensors")
    assert not [w for w in full.warnings if "less than 90%" in w]


def test_the_summary_has_the_weakest_modules_and_the_change_per_block(tmp_path: Path) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor:
        if index < 5:
            return full_rank(shape, seed=index)  # these keep little at rank 1
        return low_rank(shape, 1, seed=index)  # this keeps everything at rank 1

    base, tuned = pair(tmp_path, delta=delta)
    result, _ = extract(tmp_path, base, tuned, fixed(1))
    assert len(result.summary.weakest) == 5
    assert {m.module for m in result.summary.weakest} == {
        "blocks.0.self_attn.q_proj",
        "blocks.0.self_attn.k_proj",
        "blocks.0.self_attn.v_proj",
        "blocks.0.self_attn.output_proj",
        "blocks.0.cross_attn.q_proj",
    }
    shares = [m.energy_share or 2.0 for m in result.summary.weakest]
    assert shares == sorted(shares) and all(s < 0.9 for s in shares)
    first = result.summary.blocks[0]
    a, b = reference_tensors(base), reference_tensors(tuned)
    keys = [k for k in module_keys() if k.startswith("blocks.0.")]
    moved = sum(float(((b[f"net.{k}"] - a[f"net.{k}"]).double() ** 2).sum()) for k in keys)
    norm = sum(float((a[f"net.{k}"].double() ** 2).sum()) for k in keys)
    assert first.block == 0 and first.modules == 10
    assert first.relative_change == pytest.approx((moved / norm) ** 0.5, rel=1e-4)
    assert [item.block for item in result.summary.blocks] == list(range(28))
    one = result.modules[0]
    q = "blocks.0.self_attn.q_proj.weight"
    assert one.change == pytest.approx(
        float((b[f"net.{q}"] - a[f"net.{q}"]).double().norm() / a[f"net.{q}"].double().norm()),
        rel=1e-4,
    )


def test_the_summary_counts_ranks_and_sizes(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    result, out = extract(tmp_path, base, tuned, fixed(6))
    spread = result.summary.ranks
    assert (spread.min, spread.max) == (5, 6) and 5 <= spread.median <= 6
    assert result.summary.size_bytes == out.stat().st_size
    assert [m.rank for m in result.modules][4:7] == [6, 5, 5]  # cross q, then k and v (8 x 5)


# the check -------------------------------------------------------------------------------------


def test_check_creates_no_file_and_its_estimate_is_the_size_written_for_a_fixed_rank(
    tmp_path: Path,
) -> None:
    base, tuned = pair(tmp_path)
    before = set(names_in_dir(tmp_path))
    check = check_lora_extract(request_for(base, tuned, fixed(4)), tmp_path / "out.safetensors")
    assert set(names_in_dir(tmp_path)) == before
    assert not check.report.has_errors and check.scanned is False
    assert check.summary.candidates == 280 and check.summary.energy_share is None
    result, out = extract(tmp_path, base, tuned, fixed(4))
    assert check.estimated_bytes == read_header(out).file_size == result.summary.size_bytes
    assert check.recipe.energy_kept is None and check.target_blocks == 28


def test_the_estimate_is_the_size_written_without_hashes_too(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    check = check_lora_extract(request_for(base, tuned, fixed(4), hash_sources=False))
    _, out = extract(tmp_path, base, tuned, fixed(4), hash_sources=False)
    assert check.estimated_bytes == read_header(out).file_size


def test_a_scanning_check_gives_the_exact_ranks_energy_and_size(tmp_path: Path) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor | None:
        return None if index % 5 == 0 else full_rank(shape, seed=index)

    base, tuned = pair(tmp_path, delta=delta)
    request = request_for(base, tuned, rule(RankMethod.SV_FRO, 0.8, 8))
    bound = check_lora_extract(request)
    scanned = check_lora_extract(request, scan=True)
    result, out = extract(tmp_path, base, tuned, rule(RankMethod.SV_FRO, 0.8, 8))
    assert bound.estimated_bytes >= scanned.estimated_bytes
    assert scanned.scanned and scanned.estimated_bytes == read_header(out).file_size
    assert scanned.summary.energy_share == pytest.approx(result.summary.energy_share)
    assert [m.rank for m in scanned.modules] == [m.rank for m in result.modules]
    assert scanned.summary.identical == result.summary.identical == 56


def test_a_scanning_check_reports_progress_and_can_be_cancelled(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    calls: list[tuple[int, int]] = []
    check_lora_extract(
        request_for(base, tuned, fixed(2)), scan=True, progress=lambda d, t: calls.append((d, t))
    )
    assert calls and calls[-1][0] <= calls[-1][1]
    with pytest.raises(Cancelled):
        check_lora_extract(request_for(base, tuned), scan=True, cancel=lambda: True)


def test_a_scanning_check_with_nothing_to_extract_raises(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path, delta=lambda key, shape, index: None)
    with pytest.raises(NothingToExtract):
        check_lora_extract(request_for(base, tuned), scan=True)


def test_check_reports_a_destination_that_cannot_be_used(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    for dest in (base, tuned, tmp_path / "x.bin"):
        check = check_lora_extract(request_for(base, tuned), dest)
        (error,) = check.report.errors
        assert error.code is Code.DESTINATION_REFUSED and error.level is Level.ERROR


def test_check_reports_unfinished_files_beside_the_destination(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    (tmp_path / "out.safetensors.0123456789abcdef.partial").write_bytes(b"x")
    check = check_lora_extract(request_for(base, tuned), tmp_path / "out.safetensors")
    assert Code.LEFTOVER_PARTIALS in {f.code for f in check.report.warnings}


def test_a_name_the_recipe_stores_in_another_form_is_reported(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    odd = tmp_path / "a​b.safetensors"
    odd.write_bytes(tuned.read_bytes())
    check = check_lora_extract(request_for(base, odd))
    assert Code.RECORDED_NAME_DIFFERS in {f.code for f in check.report.warnings}


def test_a_check_raises_the_errors_of_the_inputs(tmp_path: Path) -> None:
    from anima_merger.core.arch import LoraNotCheckpoint
    from tests.unit.lora_merge_helpers import make_lora

    base, _ = pair(tmp_path)
    lora = make_lora(tmp_path, "l.safetensors")
    with pytest.raises(LoraNotCheckpoint):
        check_lora_extract(request_for(base, lora))
