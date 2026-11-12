"""The base checkpoint: the sum of the updates against the weights it changes."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from anima_merger.core.compat_errors import BaseCheckpointMismatch
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import TensorReader
from tests.synthetic import PREFIX_AESTHETIC, TINY_DIMS, write_checkpoint
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_helpers import dense_for, factors_lora, random_fn, run
from tests.unit.conversion_helpers import poke_f32, reference_tensors
from tests.unit.lora_merge_helpers import entry


def expected_change(
    ckpt: Path, parts: list[dict[str, torch.Tensor]], prefix: str = "net."
) -> dict[int | None, float]:
    """block (None: all) -> |sum of updates| / |W| over the touched tensors, from dense math."""
    weights = reference_tensors(ckpt)
    sums: dict[int, tuple[float, float]] = {}
    for module in sorted(set().union(*parts)):
        update = torch.stack([p[module] for p in parts if module in p]).sum(0)
        w = weights[f"{prefix}{module}.weight"].double()
        block = int(module.split(".")[1])
        old = sums.get(block, (0.0, 0.0))
        sums[block] = (old[0] + float(update.square().sum()), old[1] + float(w.square().sum()))
    result: dict[int | None, float] = {b: math.sqrt(u / w) for b, (u, w) in sums.items()}
    result[None] = math.sqrt(sum(u for u, _ in sums.values()) / sum(w for _, w in sums.values()))
    return result


def test_the_relative_change_equals_a_full_matrix_computation(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32", seed=3)
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1, rank=3))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    report = run([entry(a, 0.7), entry(b, -1.2)], base=read_header(ckpt))
    want = expected_change(ckpt, [dense_for(a, 0.7), dense_for(b, -1.2)])
    assert report.combined.relative_to_touched_base == pytest.approx(want[None], rel=1e-5)
    for row in report.combined.blocks:
        assert row.relative_to_touched_base == pytest.approx(want[row.block], rel=1e-5)
    weights = reference_tensors(ckpt)
    touched = sum(
        float(weights[f"net.{m}.weight"].double().square().sum()) for m in dense_for(a, 1.0)
    )
    assert report.combined.base_norm == pytest.approx(math.sqrt(touched), rel=1e-6)


def test_the_prefix_of_the_base_is_handled(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32", seed=3, prefix=PREFIX_AESTHETIC)
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    report = run([entry(a), entry(b)], base=read_header(ckpt))
    want = expected_change(ckpt, [dense_for(a, 1.0), dense_for(b, 1.0)], PREFIX_AESTHETIC)
    assert report.combined.relative_to_touched_base == pytest.approx(want[None], rel=1e-5)


def test_a_bf16_base_is_read_as_float32(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="BF16", seed=3)
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    report = run([entry(a), entry(b)], base=read_header(ckpt))
    want = expected_change(ckpt, [dense_for(a, 1.0), dense_for(b, 1.0)])
    assert report.combined.relative_to_touched_base == pytest.approx(want[None], rel=1e-4)


def test_without_a_base_there_is_no_relative_change(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    combined = run([entry(a), entry(b)]).combined
    assert combined.relative_to_touched_base is None
    assert combined.base_norm is None
    assert all(row.relative_to_touched_base is None for row in combined.blocks)


def test_a_base_of_another_generation_is_refused_with_what_to_do(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=40)
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    with pytest.raises(BaseCheckpointMismatch, match=r"40 blocks.*28 blocks.*leave the base out"):
        run([entry(a), entry(b)], base=read_header(ckpt))


def test_a_base_smaller_than_the_largest_lora_is_refused(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=28)
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), blocks=28)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2), blocks=40)
    with pytest.raises(BaseCheckpointMismatch, match="of 40 blocks"):
        run([entry(a), entry(b)], base=read_header(ckpt))


def test_a_base_with_other_shapes_is_refused(tmp_path: Path) -> None:
    wider = write_checkpoint(
        tmp_path / "wide.safetensors", blocks=28, dims=replace(TINY_DIMS, hidden=16)
    )
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    with pytest.raises(
        BaseCheckpointMismatch, match=r"changes a matrix of .* the checkpoint has shape"
    ):
        run([entry(a), entry(b)], base=read_header(wider))


def test_a_base_without_the_tensor_is_refused(tmp_path: Path) -> None:
    from tests.st_files import write_safetensors

    ckpt = make_checkpoint(tmp_path)
    header = read_header(ckpt)
    key = "net.blocks.3.self_attn.q_proj.weight"
    kept = {k: (i.dtype, i.shape) for k, i in header.tensors.items() if k != key}
    broken = write_safetensors(tmp_path / "broken.safetensors", kept)
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    with pytest.raises(BaseCheckpointMismatch):
        run([entry(a), entry(b)], base=read_header(broken))


def test_a_file_that_is_not_a_checkpoint_is_refused_as_the_base(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    with pytest.raises(BaseCheckpointMismatch, match="not a checkpoint this version can use"):
        run([entry(a), entry(b)], base=read_header(b))


def test_only_the_tensors_the_loras_touch_are_read_from_the_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    low = lambda m: m.path.startswith(("blocks.0.", "blocks.1."))  # noqa: E731
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), only=low)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2), only=low)
    seen: list[tuple[Path, str]] = []
    original = TensorReader.read

    def spy(self: TensorReader, key: str, **kwargs: bool) -> torch.Tensor:
        seen.append((self.header.path, key))
        return original(self, key, **kwargs)

    monkeypatch.setattr(TensorReader, "read", spy)
    run([entry(a), entry(b)], base=read_header(ckpt))
    from_base = [key for path, key in seen if path == ckpt]
    assert len(from_base) == len(set(from_base)) == 20
    assert {key.split(".")[1] for key in from_base} == {"blocks"}
    assert {int(key.split(".")[2]) for key in from_base} == {0, 1}


def test_a_base_tensor_that_cannot_be_read_is_a_problem_not_an_error(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    poke_f32(ckpt, "net.blocks.2.mlp.layer1.weight", 0, float("nan"))
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    report = run([entry(a), entry(b)], base=read_header(ckpt))
    (problem,) = report.problems
    assert (problem.lora, problem.module) == (-1, "blocks.2.mlp.layer1")
    assert report.combined.relative_to_touched_base is not None
    assert report.combined.blocks[3].relative_to_touched_base is not None


def test_the_relative_change_is_named_for_the_touched_base_and_says_when_partial(
    tmp_path: Path,
) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    whole = run([entry(a), entry(b)], base=read_header(ckpt)).combined
    assert hasattr(whole, "relative_to_touched_base")
    assert getattr(whole, "base_unread_modules", None) == 0
    poke_f32(ckpt, "net.blocks.2.mlp.layer1.weight", 0, float("nan"))
    partial = run([entry(a), entry(b)], base=read_header(ckpt)).combined
    assert getattr(partial, "base_unread_modules", None) == 1


def test_three_loras_with_a_base_equal_the_dense_full_matrix_computation(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32", seed=5)
    paths = [
        factors_lora(tmp_path, f"l{i}.safetensors", random_fn(i, rank=2 + i)) for i in (1, 2, 3)
    ]
    strengths = [0.8, 1.1, -0.6]
    report = run(
        [entry(p, s) for p, s in zip(paths, strengths, strict=True)], base=read_header(ckpt)
    )
    parts = [dense_for(p, s) for p, s in zip(paths, strengths, strict=True)]
    total = sum(float(torch.stack([p[m] for p in parts]).sum(0).square().sum()) for m in parts[0])
    biggest = max(math.sqrt(sum(float(v.square().sum()) for v in p.values())) for p in parts)
    assert report.combined.strength_ratio == pytest.approx(math.sqrt(total) / biggest, rel=1e-6)
    want = expected_change(ckpt, parts)
    assert getattr(report.combined, "relative_to_touched_base", None) == pytest.approx(
        want[None], rel=1e-5
    )
    for row in report.combined.blocks:
        assert row.strength_ratio is not None
