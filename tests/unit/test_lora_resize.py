"""Resizing a LoRA: the numbers, the file, the options, the check and the cancel."""

import json
import statistics
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_rank_rules import choose_rank
from anima_merger.core.lora_resize import check_lora_resize
from anima_merger.core.precision import Precision
from anima_merger.core.recipe import RECIPE_KEY, read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from tests.unit.conversion_helpers import names_in_dir, reference_tensors
from tests.unit.lora_merge_helpers import dense_updates, make_lora, module_ranks
from tests.unit.lora_resize_helpers import (
    fixed,
    max_error,
    resize,
    resize_request,
    sv_fro,
    truncated,
)

TOLERANCE = 1e-4
NOTE = "a resize never raises a rank"


def source_file(folder: Path, **options: object) -> Path:
    return make_lora(folder, "src.safetensors", rank=6, alpha=3.0, **options)  # type: ignore[arg-type]


# the numbers ---------------------------------------------------------------------------------


def test_a_resize_at_full_rank_gives_back_the_source(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    _, out = resize(tmp_path, source, fixed(64))
    want, got = dense_updates(source, 28), dense_updates(out, 28)
    assert set(got) == set(want)
    assert all(max_error(got[name], update) <= TOLERANCE for name, update in want.items())


def test_a_fixed_rank_is_the_truncated_svd_of_each_module(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    _, out = resize(tmp_path, source, fixed(2))
    want, got = dense_updates(source, 28), dense_updates(out, 28)
    assert set(module_ranks(out, 28).values()) == {2}
    assert all(max_error(got[n], truncated(u, 2)) <= TOLERANCE for n, u in want.items())


def test_a_dynamic_rule_gives_each_module_the_rank_of_its_own_singular_values(
    tmp_path: Path,
) -> None:
    source = source_file(tmp_path)
    rule = sv_fro(0.85)
    result, out = resize(tmp_path, source, rule)
    updates = dense_updates(source, 28)
    want = {
        name: choose_rank(rule, torch.linalg.svdvals(u).tolist(), min(6, *u.shape))
        for name, u in updates.items()
    }
    assert module_ranks(out, 28) == want
    assert len(set(want.values())) > 1
    assert {m.module: m.new_rank for m in result.modules} == want
    got = dense_updates(out, 28)
    assert all(max_error(got[n], truncated(u, want[n])) <= TOLERANCE for n, u in updates.items())


def test_the_energy_is_one_minus_the_discarded_share(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, fixed(2))
    updates = dense_updates(source, 28)
    for item in result.modules:
        squares = torch.linalg.svdvals(updates[item.module]).square()
        assert item.energy_share == pytest.approx(
            float(squares[: item.new_rank].sum() / squares.sum()), rel=1e-4
        )
    kept = sum(float(torch.linalg.svdvals(u)[:2].square().sum()) for u in updates.values())
    total = sum(float(torch.linalg.svdvals(u).square().sum()) for u in updates.values())
    assert result.summary.energy_share == pytest.approx(kept / total, rel=1e-4)
    assert result.recipe.energy_kept == pytest.approx(kept / total, abs=1e-5)


def test_a_rank_above_the_module_rank_keeps_the_module_and_warns_once(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, out = resize(tmp_path, source, fixed(20))
    assert all(m.new_rank <= m.old_rank for m in result.modules)
    assert {m.old_rank for m in result.modules} == {6}
    assert result.summary.energy_share == pytest.approx(1.0, abs=1e-9)
    assert result.summary.below_request == len(result.modules)
    notes = [w for w in result.warnings if NOTE in w]
    assert len(notes) == 1
    assert (
        f"{len(result.modules)} of {len(result.modules)} modules have a rank below the 20 asked"
        in notes[0]
    )
    got, want = dense_updates(out, 28), dense_updates(source, 28)
    assert all(max_error(got[n], u) <= TOLERANCE for n, u in want.items())


def test_a_lower_rank_than_the_modules_has_no_note(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, fixed(4))
    assert result.summary.below_request == 0
    assert not [w for w in result.warnings if NOTE in w]


def test_a_dynamic_rule_names_its_limit_in_the_note_about_small_modules(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, sv_fro(0.9, 20))
    (note,) = [w for w in result.warnings if NOTE in w]
    assert "the rule may give (20)" in note


def test_a_module_with_no_update_gets_rank_one_with_a_dynamic_rule(tmp_path: Path) -> None:
    source = make_lora(tmp_path, "src.safetensors", rank=4)
    tensors = load_file(source)
    zero = next(name for name in tensors if name.endswith("lora_up.weight"))
    tensors[zero] = torch.zeros_like(tensors[zero])
    zeroed = tmp_path / "zero.safetensors"
    save_file(tensors, zeroed, metadata=dict(read_header(source).metadata))
    result, out = resize(tmp_path, zeroed, sv_fro(0.9))
    ranks = {m.module: m for m in result.modules}
    stem = zero.removesuffix(".lora_up.weight")
    (name,) = [n for n in ranks if stem.endswith(n.replace(".", "_"))]
    assert ranks[name].new_rank == 1 and ranks[name].energy_share == 1.0
    assert set(module_ranks(out, 28)) == set(ranks)  # the module is kept


def test_the_ranks_of_the_summary(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, sv_fro(0.85))
    before = [m.old_rank for m in result.modules]
    after = [m.new_rank for m in result.modules]
    summary = result.summary
    assert (summary.rank_before.min, summary.rank_before.max) == (min(before), max(before))
    assert summary.rank_before.median == statistics.median(before)
    assert (summary.rank_after.min, summary.rank_after.max) == (min(after), max(after))
    assert summary.rank_after.median == statistics.median(after)
    assert summary.modules == len(result.modules)


def test_the_sizes_of_the_summary_are_the_two_files(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, out = resize(tmp_path, source, fixed(2))
    assert result.summary.size_before == source.stat().st_size
    assert result.summary.size_after == out.stat().st_size < result.summary.size_before


def test_the_weakest_modules_are_the_five_with_the_lowest_energy(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, fixed(1))
    shares = sorted(m.energy_share for m in result.modules if m.energy_share is not None)
    weakest = result.summary.weakest
    assert len(weakest) == 5
    assert [m.energy_share for m in weakest] == shares[:5]


def test_a_loss_under_ninety_percent_is_a_warning_in_the_style_of_the_merge(
    tmp_path: Path,
) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, fixed(1))
    (text,) = [w for w in result.warnings if "of the energy" in w]
    assert text.startswith("At rank 1,") and "the update of the LoRA" in text
    assert "concat" not in text and "to verify on Anima" in text


# the file ------------------------------------------------------------------------------------


def test_a_40_block_lora_stays_a_40_block_lora(tmp_path: Path) -> None:
    source = source_file(tmp_path, blocks=40)
    result, out = resize(tmp_path, source, fixed(2))
    assert set(dense_updates(out, 40)) == set(dense_updates(source, 40))
    assert result.recipe.target_blocks == 40 and len(result.modules) == 400


def test_the_text_encoder_part_is_resized_with_the_same_rule(tmp_path: Path) -> None:
    source = source_file(tmp_path, text_encoder=True)
    result, out = resize(tmp_path, source, fixed(2))
    ranks = module_ranks(out, 28)
    te = [m for m in result.modules if m.text_encoder]
    assert (
        te
        and all(m.new_rank == 2 for m in te)
        and all(ranks[m.module.removeprefix("model.")] == 2 for m in te)
    )


def test_the_text_encoder_part_can_be_left_out(tmp_path: Path) -> None:
    source = source_file(tmp_path, text_encoder=True)
    result, out = resize(tmp_path, source, fixed(2), include_text_encoder=False)
    assert not [m for m in result.modules if m.text_encoder]
    assert not [key for key in reference_tensors(out) if key.startswith("lora_te_")]
    assert result.recipe.include_text_encoder is False
    assert any("text encoder" in w and "leave out" in w for w in result.warnings)


def test_the_metadata_of_the_source_is_kept_by_default(tmp_path: Path) -> None:
    source = source_file(tmp_path, metadata={"modelspec.title": "My style", "ss_network_dim": "6"})
    _, out = resize(tmp_path, source, fixed(2))
    meta = read_header(out).metadata
    assert meta["modelspec.title"] == "My style" and meta["ss_base_model_version"] == "anima"
    assert meta["ss_network_dim"] == "2" and meta["ss_network_alpha"] == "2"
    assert RECIPE_KEY in meta


def test_the_rank_is_not_written_when_the_modules_differ(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    _, out = resize(tmp_path, source, sv_fro(0.85))
    assert "ss_network_dim" not in read_header(out).metadata


@pytest.mark.parametrize("option", ["merged", "minimal", "all"])
def test_the_other_metadata_options_work(tmp_path: Path, option: str) -> None:
    source = source_file(tmp_path, metadata={"ss_tag_frequency": json.dumps({"d": {"cat": 3}})})
    result, out = resize(tmp_path, source, fixed(2), metadata=option)
    meta = read_header(out).metadata
    assert result.recipe.metadata == option and RECIPE_KEY in meta
    assert ("lora1.ss_base_model_version" in meta) is (option == "all")


def test_the_peft_output_has_no_alpha_and_the_same_updates(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    _, out = resize(tmp_path, source, fixed(64), file_format="peft")
    assert not [key for key in reference_tensors(out) if key.endswith("alpha")]
    got, want = dense_updates(out, 28), dense_updates(source, 28)
    assert all(max_error(got[n], u) <= TOLERANCE for n, u in want.items())


def test_a_peft_source_can_be_written_as_kohya(tmp_path: Path) -> None:
    source = make_lora(tmp_path, "src.safetensors", rank=4, fmt="peft")
    _, out = resize(tmp_path, source, fixed(2))
    assert any(key.endswith(".alpha") for key in reference_tensors(out))


def test_the_precision_can_be_chosen(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    _, out = resize(tmp_path, source, fixed(64), precision=Precision.BF16)
    types = {
        t.dtype for k, t in read_header(out).tensors.items() if "lora_" in k and "alpha" not in k
    }
    assert types == {"BF16"}
    got, want = dense_updates(out, 28), dense_updates(source, 28)
    assert all(max_error(got[n], u) <= 2e-2 for n, u in want.items())


def test_the_precision_of_the_source_is_kept_by_default(tmp_path: Path) -> None:
    source = source_file(tmp_path, dtype="BF16")
    _, out = resize(tmp_path, source, fixed(2))
    kinds = {t.dtype for k, t in read_header(out).tensors.items() if k.endswith("weight")}
    assert kinds == {"BF16"}


def test_the_recipe_says_it_is_a_resize_and_reads_back(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, out = resize(tmp_path, source, sv_fro(0.9, 16))
    recipe = read_any_recipe(read_header(out))
    assert isinstance(recipe, LoraMergeRecipe) and recipe == result.recipe
    assert recipe.operation == "lora_resize" and recipe.mode == "svd" and recipe.rank == 16
    assert (recipe.rank_method, recipe.rank_param) == ("sv_fro", 0.9)
    assert len(recipe.loras) == 1 and recipe.loras[0].strength == 1.0
    assert recipe.loras[0].sha256 is not None and recipe.method == "lora resize"


def test_hashing_can_be_turned_off(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, fixed(2), hash_sources=False)
    assert result.recipe.loras[0].sha256 is None


def test_a_fixed_rank_recipe_has_no_rule_fields(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    _, out = resize(tmp_path, source, fixed(2))
    data = json.loads(read_header(out).metadata[RECIPE_KEY])
    assert data["operation"] == "lora_resize" and data["rank"] == 2
    assert "rank_method" not in data


def test_the_source_is_never_changed(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    before = source.read_bytes()
    resize(tmp_path, source, fixed(2))
    assert source.read_bytes() == before


# destination, cancel, progress ---------------------------------------------------------------


def test_the_destination_rules_are_those_of_the_merge(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    (tmp_path / "taken.safetensors").write_bytes(b"x")
    with pytest.raises(SafeWriteError):
        resize(tmp_path, source, fixed(2), name="taken.safetensors")
    with pytest.raises(SafeWriteError):
        resize(tmp_path, source, fixed(2), name="out.bin")
    with pytest.raises(SafeWriteError):
        resize(tmp_path, source, fixed(2), name=source.name)
    with pytest.raises(SafeWriteError):
        resize(tmp_path, source, fixed(2), protected=[tmp_path / "out.safetensors"])
    assert not (tmp_path / "out.safetensors").exists()


def test_cancel_leaves_nothing(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    before = set(names_in_dir(tmp_path))
    calls = {"n": 0}

    def cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 40

    with pytest.raises(Cancelled):
        resize(tmp_path, source, sv_fro(0.9), cancel=cancel)
    assert set(names_in_dir(tmp_path)) == before


def test_progress_ends_at_the_total(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    seen: list[tuple[int, int]] = []
    resize(tmp_path, source, sv_fro(0.9), progress=lambda d, t: seen.append((d, t)))
    assert seen[-1][0] == seen[-1][1] and len({t for _, t in seen}) == 1
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)


# the check -----------------------------------------------------------------------------------


def test_a_check_with_a_scan_reports_ranks_size_and_energy_and_writes_nothing(
    tmp_path: Path,
) -> None:
    source = source_file(tmp_path)
    before = set(names_in_dir(tmp_path))
    check = check_lora_resize(resize_request(source, sv_fro(0.85)))
    assert set(names_in_dir(tmp_path)) == before
    assert check.scanned and check.summary.energy_share is not None
    result, out = resize(tmp_path, source, sv_fro(0.85))
    assert [(m.module, m.old_rank, m.new_rank) for m in check.modules] == [
        (m.module, m.old_rank, m.new_rank) for m in result.modules
    ]
    assert 0 <= check.estimated_bytes - out.stat().st_size <= 16
    assert check.summary.size_after == check.estimated_bytes
    assert check.summary.energy_share == pytest.approx(result.summary.energy_share, rel=1e-9)
    assert check.summary.weakest == result.summary.weakest


def test_the_estimate_of_a_fixed_rank_is_the_size_of_the_file_without_a_scan(
    tmp_path: Path,
) -> None:
    source = source_file(tmp_path)
    check = check_lora_resize(resize_request(source, fixed(3)), scan=False)
    _, out = resize(tmp_path, source, fixed(3))
    assert not check.scanned and check.summary.energy_share is None
    assert check.summary.weakest == () and check.warnings == ()
    assert 0 <= check.estimated_bytes - out.stat().st_size <= 16
    assert {m.new_rank for m in check.modules} <= {3}


def test_without_a_scan_a_dynamic_rule_shows_the_most_it_can_give(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    cheap = check_lora_resize(resize_request(source, sv_fro(0.5, 4)), scan=False)
    scanned = check_lora_resize(resize_request(source, sv_fro(0.5, 4)))
    assert all(
        a.new_rank >= b.new_rank for a, b in zip(cheap.modules, scanned.modules, strict=True)
    )
    assert cheap.estimated_bytes >= scanned.estimated_bytes


def test_the_scan_reports_progress_and_can_be_cancelled(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    seen: list[tuple[int, int]] = []
    check_lora_resize(resize_request(source, fixed(2)), progress=lambda d, t: seen.append((d, t)))
    assert seen[-1][0] == seen[-1][1]
    with pytest.raises(Cancelled):
        check_lora_resize(resize_request(source, fixed(2)), cancel=lambda: True)


def test_the_check_names_the_destination_problems(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    taken = tmp_path / "taken.safetensors"
    taken.write_bytes(b"x")
    check = check_lora_resize(resize_request(source, fixed(2)), taken, scan=False)
    assert check.report.errors


def test_the_check_has_the_warnings_of_the_energy_and_of_the_small_modules(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    low = check_lora_resize(resize_request(source, fixed(1)))
    assert any("of the energy" in w for w in low.warnings)
    big = check_lora_resize(resize_request(source, fixed(50)), scan=False)
    assert len([w for w in big.warnings if NOTE in w]) == 1


def test_the_text_encoder_finding_speaks_of_a_resize_not_a_merge(tmp_path: Path) -> None:
    source = source_file(tmp_path, text_encoder=True)
    kept = check_lora_resize(resize_request(source, fixed(2)), scan=False)
    (note,) = [f.message for f in kept.report.warnings if "text encoder part" in f.message]
    assert "resized with the same rule as the rest" in note and "merged" not in note
    assert "no loader was verified" in note
    left = check_lora_resize(
        resize_request(source, fixed(2), include_text_encoder=False), scan=False
    )
    (gone,) = [f.message for f in left.report.warnings if "text encoder part" in f.message]
    assert "the resized LoRA has none" in gone and "merged" not in gone


def test_asking_for_exactly_the_rank_of_the_modules_gives_no_note(tmp_path: Path) -> None:
    source = source_file(tmp_path)  # rank 6
    result, _ = resize(tmp_path, source, fixed(6))
    assert result.summary.below_request == 0
    assert not [w for w in result.warnings if NOTE in w]


def test_a_dynamic_rule_with_the_source_rank_as_its_ceiling_gives_no_note(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    result, _ = resize(tmp_path, source, sv_fro(0.9, 6))
    assert not [w for w in result.warnings if NOTE in w]
    assert not [
        w for w in check_lora_resize(resize_request(source, sv_fro(0.9, 6))).warnings if NOTE in w
    ]


def test_fixed_48_on_a_rank_32_like_lora_notes_every_module(tmp_path: Path) -> None:
    source = make_lora(tmp_path, "r32.safetensors", rank=32)
    check = check_lora_resize(resize_request(source, fixed(48)), scan=False)
    (note,) = [w for w in check.warnings if NOTE in w]
    assert f"{len(check.modules)} of {len(check.modules)} modules have a rank below the 48" in note


def test_with_mixed_ranks_only_the_modules_below_the_request_are_counted(tmp_path: Path) -> None:
    base = make_lora(tmp_path, "base.safetensors", rank=6, alpha=3.0)
    tensors = load_file(base)
    small = 0
    for name in list(tensors):
        if name.startswith("lora_unet_blocks_0_") and name.endswith("lora_down.weight"):
            up = name.replace("lora_down", "lora_up")
            tensors[name], tensors[up] = tensors[name][:3].clone(), tensors[up][:, :3].clone()
            small += 1
    mixed = tmp_path / "mixed.safetensors"
    save_file(tensors, mixed, metadata=dict(read_header(base).metadata))
    check = check_lora_resize(resize_request(mixed, fixed(4)), scan=False)
    assert small > 0 and check.summary.below_request == small
    (note,) = [w for w in check.warnings if NOTE in w]
    assert f"{small} of {len(check.modules)} modules have a rank below the 4 asked" in note
    result, _ = resize(tmp_path, mixed, fixed(4))
    assert {m.old_rank for m in result.modules} == {3, 6}
    assert sum(m.new_rank == 3 for m in result.modules) == small
