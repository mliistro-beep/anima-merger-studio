"""Running a bake: files, cancel, changed sources, destinations, prefix and recipe."""

import os
from pathlib import Path

import pytest
import torch

from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_apply import BakeResult
from anima_merger.core.precision import Precision
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.safety import SafetyCheckFailed
from tests.unit.bake_helpers import bake, entry, make_checkpoint, make_lora, request_for
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored


def test_the_result_names_the_file_and_has_no_partial_left(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert isinstance(result, BakeResult)
    assert result.path == out
    assert not [n for n in names_in_dir(tmp_path) if n.endswith(".partial")]
    assert read_header(out).tensors  # a readable safetensors file


def test_progress_ends_at_the_total(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    calls: list[tuple[int, int]] = []
    bake(tmp_path, ckpt, [entry(ckpt, lora)], progress=lambda d, t: calls.append((d, t)))
    assert calls
    assert calls[-1][0] == calls[-1][1]
    assert len({total for _, total in calls}) == 1
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)


def test_cancel_in_the_middle_leaves_nothing(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    seen = {"calls": 0}

    def cancel() -> bool:
        seen["calls"] += 1
        return seen["calls"] > 30

    before = set(names_in_dir(tmp_path))
    with pytest.raises(Cancelled):
        bake(tmp_path, ckpt, [entry(ckpt, lora)], cancel=cancel)
    assert set(names_in_dir(tmp_path)) == before


def test_cancel_while_hashing_leaves_nothing(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    before = set(names_in_dir(tmp_path))
    with pytest.raises(Cancelled):
        bake(tmp_path, ckpt, [entry(ckpt, lora)], cancel=lambda: True)
    assert set(names_in_dir(tmp_path)) == before


def test_a_source_that_changes_during_the_run_publishes_nothing(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    touched = {"done": False}

    def progress(done: int, total: int) -> None:
        if not touched["done"] and done > total // 2:
            touched["done"] = True
            info = lora.stat()
            os.utime(lora, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))

    before = set(names_in_dir(tmp_path))
    with pytest.raises(FileChanged):
        bake(tmp_path, ckpt, [entry(ckpt, lora)], progress=progress)
    assert touched["done"]
    assert set(names_in_dir(tmp_path)) == before


def test_the_checkpoint_changing_is_detected_too(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)

    def progress(done: int, total: int) -> None:
        if done >= total:  # at the end of the data, before the file is published
            info = ckpt.stat()
            os.utime(ckpt, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))

    with pytest.raises(FileChanged):
        bake(tmp_path, ckpt, [entry(ckpt, lora)], progress=progress)
    assert not (tmp_path / "out.safetensors").exists()


def test_the_destination_cannot_be_a_source_or_protected(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    protected = tmp_path / "keep.safetensors"
    protected.write_bytes(b"keep")
    for name in (ckpt.name, lora.name):
        with pytest.raises((SafeWriteError, SafetyCheckFailed)):
            bake(tmp_path, ckpt, [entry(ckpt, lora)], name=name)
    with pytest.raises(SafeWriteError):
        bake(tmp_path, ckpt, [entry(ckpt, lora)], name="keep.safetensors", protected=[protected])
    assert protected.read_bytes() == b"keep"
    assert read_header(ckpt).tensors and read_header(lora).tensors


def test_an_existing_destination_is_never_overwritten(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    (tmp_path / "out.safetensors").write_bytes(b"old")
    with pytest.raises(SafeWriteError):
        bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert (tmp_path / "out.safetensors").read_bytes() == b"old"


def test_a_source_that_is_not_the_one_read_before_is_refused(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    request = request_for(ckpt, [entry(ckpt, lora)])
    ckpt.write_bytes(ckpt.read_bytes()[:-8])  # cut after the header was read
    from anima_merger.core.lora_apply import bake_loras

    with pytest.raises(FileChanged):
        bake_loras(request, tmp_path / "out.safetensors", protected=[])


@pytest.mark.parametrize(
    ("source_prefix", "option", "expected"),
    [
        ("net.", "net.", "net."),
        ("model.diffusion_model.", "net.", "net."),
        ("net.", "model.diffusion_model.", "model.diffusion_model."),
        ("model.diffusion_model.", None, "model.diffusion_model."),
        ("net.", None, "net."),
    ],
)
def test_the_output_prefix_follows_the_merge_rules(
    tmp_path: Path, source_prefix: str, option: str | None, expected: str
) -> None:
    ckpt = make_checkpoint(tmp_path, prefix=source_prefix)
    lora = make_lora(tmp_path)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora)], output_prefix=option)
    keys = list(reference_tensors(out))
    assert all(key.startswith(expected) for key in keys)
    assert any(key.startswith(expected + "llm_adapter.") for key in keys)
    assert read_any_recipe(read_header(out)).output_prefix == expected  # type: ignore[union-attr]
    assert result.recipe.output_prefix == expected


def test_the_output_keeps_the_order_and_shapes_of_the_checkpoint(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    _, out = bake(tmp_path, ckpt, [entry(ckpt, lora)])
    before, after = stored(ckpt), stored(out)
    assert list(after) == list(before)
    assert all(after[k][1] == before[k][1] for k in before)
    ours = reference_tensors(out)
    assert all(torch.isfinite(v).all() for v in ours.values())


def test_the_metadata_is_the_recipe_alone(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, metadata={"title": "mine"})
    lora = make_lora(tmp_path, metadata={"ss_note": "x"})
    _, out = bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert set(read_header(out).metadata) == {"anima_merger.recipe"}


def test_hashing_can_be_turned_off(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora)], hash_sources=False)
    assert result.recipe.checkpoint.sha256 is None
    assert all(item.sha256 is None for item in result.recipe.loras)
    hashed, _ = bake(tmp_path, ckpt, [entry(ckpt, lora)], name="h.safetensors")
    assert hashed.recipe.checkpoint.sha256 is not None
    assert hashed.recipe.loras[0].sha256 is not None


def test_the_same_lora_twice_adds_the_two_updates(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    _, twice = bake(
        tmp_path, ckpt, [entry(ckpt, lora, 0.5), entry(ckpt, lora, 0.25)],
        name="twice.safetensors", precision=Precision.FP32,
    )  # fmt: skip
    _, once = bake(
        tmp_path,
        ckpt,
        [entry(ckpt, lora, 0.75)],
        name="once.safetensors",
        precision=Precision.FP32,
    )
    for key, value in reference_tensors(twice).items():
        torch.testing.assert_close(value, reference_tensors(once)[key], rtol=1e-5, atol=1e-6)
