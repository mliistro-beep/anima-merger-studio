"""Running the epoch comparison: the base, cancel, progress, damaged and changed files."""

import os
from pathlib import Path

import pytest
import torch

from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.compat_errors import BaseCheckpointMismatch, NoModulesMeasured
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.io_tensor_data import TensorReader
from anima_merger.core.jobs import Cancelled
from anima_merger.core.safety_types import Code
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_helpers import dense_for, factors_lora, random_fn
from tests.unit.conversion_helpers import poke_f32, reference_tensors
from tests.unit.epochs_helpers import (
    coefficient_epochs,
    compare,
    dense_epochs,
    entries_of,
    norm,
    write_epochs,
)

DOWN_NAN = "lora_unet_blocks_2_mlp_layer1.lora_down.weight"


def factor_bytes(path: Path) -> int:
    return sum(
        info.nbytes
        for key, info in read_header(path).tensors.items()
        if key.endswith((".lora_down.weight", ".lora_up.weight"))
    )


def test_the_update_over_the_base_is_measured_per_epoch(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32", seed=3)
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2, rank=3), random_fn(3)])
    report = compare(entries_of(paths), base=read_header(ckpt))
    weights = reference_tensors(ckpt)
    dense = dense_epochs(paths)
    touched = sum(float(weights[f"net.{m}.weight"].double().square().sum()) for m in dense[0])
    for k, row in enumerate(report.epochs):
        assert row.relative_to_base == pytest.approx(norm(dense[k]) / touched**0.5, rel=1e-5)


def test_the_base_tensor_is_read_once_per_module_for_all_the_epochs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2), random_fn(3)])
    seen: list[tuple[Path, str]] = []
    original = TensorReader.read

    def spy(self, key, **kwargs):  # type: ignore[no-untyped-def]
        seen.append((self.header.path, key))
        return original(self, key, **kwargs)

    monkeypatch.setattr(TensorReader, "read", spy)
    compare(entries_of(paths), base=read_header(ckpt))
    from_base = [key for path, key in seen if path == ckpt]
    assert len(from_base) == len(set(from_base)) == len(dense_for(paths[0], 1.0))


def test_a_base_of_another_generation_is_refused_with_what_to_do(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=40)
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    with pytest.raises(BaseCheckpointMismatch, match=r"40 blocks.*28 blocks.*leave the base out"):
        compare(entries_of(paths), base=read_header(ckpt))


def test_a_base_tensor_that_cannot_be_read_is_a_problem_not_an_error(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    poke_f32(ckpt, "net.blocks.2.mlp.layer1.weight", 0, float("nan"))
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    report = compare(entries_of(paths), base=read_header(ckpt))
    (problem,) = report.problems
    assert (problem.lora, problem.module, problem.name) == (
        -1,
        "blocks.2.mlp.layer1",
        "base checkpoint",
    )
    assert report.modules_measured == 280
    weights = reference_tensors(ckpt)
    dense = dense_epochs(paths)
    others = [m for m in dense[0] if m != "blocks.2.mlp.layer1"]
    touched = sum(float(weights[f"net.{m}.weight"].double().square().sum()) for m in others)
    for k, row in enumerate(report.epochs):
        update = norm({m: dense[k][m] for m in others})
        assert row.relative_to_base == pytest.approx(update / touched**0.5, rel=1e-5)
    (finding,) = [f for f in report.findings if f.code is Code.EPOCHS_MODULE_PROBLEM]
    assert "base checkpoint" in finding.message
    assert "blocks.2.mlp.layer1" in finding.message
    assert "1 module" in finding.message
    assert [f for f in report.findings if f.code is Code.EPOCHS_FILE_PROBLEM] == []


def test_cancel_is_asked_before_each_module_and_stops_the_run(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    asked: list[int] = []
    calls: list[tuple[int, int]] = []

    def cancel() -> bool:
        asked.append(1)
        return len(asked) == 4

    with pytest.raises(Cancelled):
        compare(
            entries_of(paths),
            cancel=cancel,
            progress=lambda done, total: calls.append((done, total)),
        )
    assert len(asked) == 4
    assert len(calls) == 3


def test_cancel_before_the_first_module_reads_nothing(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    calls: list[tuple[int, int]] = []
    with pytest.raises(Cancelled):
        compare(
            entries_of(paths),
            cancel=lambda: True,
            progress=lambda done, total: calls.append((done, total)),
        )
    assert calls == []


def test_progress_counts_the_bytes_of_the_factors_to_the_total(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2, rank=3), random_fn(3)])
    calls: list[tuple[int, int]] = []
    compare(entries_of(paths), progress=lambda done, total: calls.append((done, total)))
    expected = sum(factor_bytes(p) for p in paths)
    assert len(calls) == 280
    assert {total for _, total in calls} == {expected}
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)
    assert calls[-1] == (expected, expected)


def test_progress_with_a_base_counts_the_base_tensors_too(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    modules = set(dense_for(paths[0], 1.0))
    base_bytes = sum(
        info.nbytes
        for key, info in read_header(ckpt).tensors.items()
        if key.startswith("net.") and key.removeprefix("net.").removesuffix(".weight") in modules
    )
    calls: list[tuple[int, int]] = []
    compare(
        entries_of(paths),
        base=read_header(ckpt),
        progress=lambda done, total: calls.append((done, total)),
    )
    expected = sum(factor_bytes(p) for p in paths) + base_bytes
    assert {total for _, total in calls} == {expected}
    assert calls[-1] == (expected, expected)


def test_a_file_that_changes_during_the_run_is_refused(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    state = {"calls": 0}

    def cancel() -> bool:
        state["calls"] += 1
        if state["calls"] == 5:
            os.utime(paths[0], ns=(1_000_000_000, 1_000_000_000))
        return False

    with pytest.raises(FileChanged):
        compare(entries_of(paths), cancel=cancel)


def test_a_tensor_with_nan_is_a_problem_and_the_module_is_left_out_of_every_epoch(
    tmp_path: Path,
) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0, 3.0])
    poke_f32(paths[1], DOWN_NAN, 0, float("nan"))
    report = compare(entries_of(paths))
    (problem,) = report.problems
    assert (problem.lora, problem.name, problem.module) == (1, paths[1].name, "blocks.2.mlp.layer1")
    assert "NaN" in problem.problem or "infinite" in problem.problem
    assert report.modules_measured == 279
    dense = dense_epochs(paths)
    want = {m: t for m, t in dense[0].items() if m != "blocks.2.mlp.layer1"}
    assert report.epochs[0].norm == pytest.approx(norm(want), rel=1e-5)
    assert report.epochs[1].movement == pytest.approx(1.0, abs=1e-5)
    (finding,) = [f for f in report.findings if f.code is Code.EPOCHS_MODULE_PROBLEM]
    assert finding.message.startswith("1 module(s) could not be measured and were left out")
    assert "blocks.2.mlp.layer1" in finding.message


def test_an_epoch_file_with_problems_gets_its_own_warning(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0, 3.0])
    poke_f32(paths[1], DOWN_NAN, 0, float("nan"))
    report = compare(entries_of(paths))
    (finding,) = [f for f in report.findings if f.code is Code.EPOCHS_FILE_PROBLEM]
    assert finding.message == (
        f"{paths[1].name}: 1 of its modules could not be measured (NaN or infinite numbers, or "
        "numbers too large to measure). They are left out of every epoch, not only of this one, "
        "so the comparison does not cover them. If that is most of its modules, the training "
        "probably diverged at this epoch: run the comparison again without this file"
    )


def test_a_module_with_a_problem_in_two_epochs_is_counted_once_in_the_summary(
    tmp_path: Path,
) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0, 3.0])
    poke_f32(paths[0], DOWN_NAN, 0, float("nan"))
    poke_f32(paths[2], DOWN_NAN, 0, float("nan"))
    report = compare(entries_of(paths))
    assert len(report.problems) == 2
    assert report.modules_measured == 279
    (summary,) = [f for f in report.findings if f.code is Code.EPOCHS_MODULE_PROBLEM]
    assert summary.message.startswith("1 module(s) could not be measured")
    per_file = [f for f in report.findings if f.code is Code.EPOCHS_FILE_PROBLEM]
    assert [f.message.split(": ")[0] for f in per_file] == [paths[0].name, paths[2].name]
    assert all(": 1 of its modules" in f.message for f in per_file)


def test_most_of_a_file_diverged_is_a_warning_with_the_count(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0, 3.0])
    keys = [k for k in read_header(paths[1]).tensors if k.endswith(".lora_down.weight")]
    for key in keys[:-1]:
        poke_f32(paths[1], key, 0, float("nan"))
    report = compare(entries_of(paths))
    assert report.modules_measured == 1
    (finding,) = [f for f in report.findings if f.code is Code.EPOCHS_FILE_PROBLEM]
    assert f"{paths[1].name}: {len(keys) - 1} of its modules" in finding.message


def test_when_no_module_can_be_measured_the_files_with_problems_are_named(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0, 3.0])
    for key in read_header(paths[1]).tensors:
        if key.endswith(".lora_down.weight"):
            poke_f32(paths[1], key, 0, float("nan"))
    with pytest.raises(NoModulesMeasured) as caught:
        compare(entries_of(paths))
    assert str(caught.value) == (
        "no module of the DiT could be measured: every one of them has a problem (NaN or "
        f"infinite numbers, or numbers too large to measure) in {paths[1].name!r}. The file is "
        "probably damaged, or the training diverged at that epoch: run the comparison again "
        "without it, or save it again"
    )


def test_several_files_with_problems_are_all_named(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0, 3.0])
    for path in (paths[0], paths[2]):
        for key in read_header(path).tensors:
            if key.endswith(".lora_down.weight"):
                poke_f32(path, key, 0, float("nan"))
    with pytest.raises(NoModulesMeasured) as caught:
        compare(entries_of(paths))
    assert f"{paths[0].name!r}, {paths[2].name!r}" in str(caught.value)
    assert "without them" in str(caught.value)


def test_files_that_only_train_the_text_encoder_have_nothing_to_compare(tmp_path: Path) -> None:
    paths = [
        factors_lora(
            tmp_path,
            f"te{k}.safetensors",
            random_fn(k),
            text_encoder=True,
            only=lambda m: m.text_encoder,
            metadata={"ss_epoch": str(k)},
        )
        for k in (1, 2)
    ]
    with pytest.raises(NoModulesMeasured) as caught:
        compare(entries_of(paths))
    assert str(caught.value) == (
        "the files do not train any module of the DiT (only text encoder modules were found), "
        "so there is nothing to compare. Give LoRAs of the DiT, the part that makes the images"
    )


def test_the_report_is_plain_data(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 2.0])))
    assert isinstance(report, EpochsReport)
    assert report.modules_measured == 280
    assert not any(isinstance(v, torch.Tensor) for r in report.epochs for v in vars(r).values())
