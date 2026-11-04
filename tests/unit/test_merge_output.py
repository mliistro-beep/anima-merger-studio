"""What a merge writes: prefix, precision, metadata, recipe, reproducibility and cleanup."""

import hashlib
from pathlib import Path

import pytest
import torch

from anima_merger.core import merge_ckpt
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import TensorReadError
from anima_merger.core.jobs import Cancelled
from anima_merger.core.merge_ckpt import merge_checkpoints
from anima_merger.core.methods import NonFiniteResult
from anima_merger.core.precision import Precision, PrecisionOverflow
from anima_merger.core.recipe import RECIPE_KEY, read_recipe
from tests.unit.conversion_helpers import names_in_dir, poke_f32, reference_tensors, stored
from tests.unit.merge_helpers import ckpt, expect_blend, merge, request_for, weights_for

DIFFUSION = "model.diffusion_model."


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, f"{n}.safetensors", seed=i + 1) for i, n in enumerate("ab")]


def sources_only(folder: Path, *names: str) -> list[str]:
    return sorted(names)


def test_the_default_prefix_is_net_whatever_a_has(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", prefix=DIFFUSION)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    result, out = merge(tmp_path, [a, b], glob=0.0)
    assert all(key.startswith("net.") for key in stored(out))
    assert result.recipe.output_prefix == "net."
    assert [s.prefix for s in result.recipe.sources] == [DIFFUSION, "net."]


def test_the_prefix_of_a_can_be_kept(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", prefix=DIFFUSION)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    result, out = merge(tmp_path, [a, b], output_prefix=None)
    assert all(key.startswith(DIFFUSION) for key in stored(out))
    assert result.recipe.output_prefix == DIFFUSION


def test_the_stored_type_of_a_is_kept_per_tensor_by_default(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", dtype="BF16")
    b = ckpt(tmp_path, "b.safetensors", seed=2, dtype="F32")
    result, out = merge(tmp_path, [a, b])
    assert {dtype for dtype, _, _ in stored(out).values()} == {"BF16"}
    assert result.recipe.precision == "keep"


def test_fp16_encodes_every_blended_tensor(tmp_path: Path, pair: list[Path]) -> None:
    result, out = merge(tmp_path, pair, precision=Precision.FP16)
    assert {dtype for dtype, _, _ in stored(out).values()} == {"F16"}
    assert result.recipe.precision == "fp16"
    expect_blend(tmp_path, out, pair[0], pair[1], 0.5, lambda key: True)


def test_a_precision_re_encodes_tensors_kept_from_a_too(tmp_path: Path, pair: list[Path]) -> None:
    result, out = merge(tmp_path, pair, glob=0.0, precision=Precision.FP32)
    assert {dtype for dtype, _, _ in stored(out).values()} == {"F32"}
    assert result.stats.reencoded == len(stored(out))
    got, a = reference_tensors(out), reference_tensors(pair[0])
    for key, value in got.items():
        assert torch.equal(value, a[key].float())


def test_buffers_and_opaque_groups_stay_as_stored_whatever_the_precision(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", blocks=40)
    b = ckpt(tmp_path, "b.safetensors", blocks=40, seed=2)
    _, out = merge(tmp_path, [a, b], precision=Precision.FP16)
    written, source = stored(out), stored(a)
    pos = [key for key in written if "pos_embedder" in key]
    assert len(pos) == 3
    for key in pos:
        assert written[key] == source[key]
        assert written[key][0] == "BF16"
    assert all(v[0] == "F16" for k, v in written.items() if "pos_embedder" not in k)


def test_fp8_follows_the_rules_and_the_warning_of_the_precision_module(
    tmp_path: Path, pair: list[Path]
) -> None:
    result, out = merge(tmp_path, pair, precision=Precision.FP8)
    assert {dtype for dtype, _, _ in stored(out).values()} == {"F8_E4M3"}
    assert any("fp8 keeps only 3 bits" in w for w in result.warnings)


def test_fp8_with_nothing_converted_says_so(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", dtype="BF16")
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    first, mid = merge(tmp_path, [a, b], name="m.safetensors", precision=Precision.FP8)
    result, _ = merge(tmp_path, [mid, b], name="n.safetensors", glob=0.0, precision=Precision.FP8)
    assert any("already stores its weights in fp8" in w for w in result.warnings)


def test_a_value_beyond_fp8_is_an_error_and_nothing_is_left(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", dtype="F32")
    b = ckpt(tmp_path, "b.safetensors", seed=2, dtype="F32")
    poke_f32(a, "net.x_embedder.proj.1.weight", 0, 1000.0)
    with pytest.raises(PrecisionOverflow):
        merge(tmp_path, [a, b], glob=0.0, precision=Precision.FP8)
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_the_output_metadata_is_the_recipe_alone(tmp_path: Path) -> None:
    meta = {"modelspec.title": "Mine", "ss_note": "x", "sshs_model_hash": "abc"}
    a = ckpt(tmp_path, "a.safetensors", metadata=meta)
    b = ckpt(tmp_path, "b.safetensors", seed=2, metadata={"other": "y"})
    result, out = merge(tmp_path, [a, b])
    assert dict(read_header(out).metadata) == {RECIPE_KEY: result.recipe.to_json()}


def test_the_recipe_in_the_file_is_the_recipe_of_the_result(
    tmp_path: Path, pair: list[Path]
) -> None:
    weights = weights_for(pair[0], 0.5).with_block(3, 0.25)
    result, out = merge(tmp_path, pair, weights=weights, seed=42, method="slerp")
    recipe = read_recipe(read_header(out))
    assert recipe == result.recipe
    assert recipe.method == "slerp" and recipe.seed == 42
    assert [(s.role, s.file_name, s.block_count) for s in recipe.sources] == [
        ("A", "a.safetensors", 28),
        ("B", "b.safetensors", 28),
    ]
    assert recipe.block_weights(weights.profile) == weights
    assert str(tmp_path) not in result.recipe.to_json()


def test_source_hashes_are_computed_by_default(tmp_path: Path, pair: list[Path]) -> None:
    result, _ = merge(tmp_path, pair)
    assert [s.sha256 for s in result.recipe.sources] == [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in pair
    ]


def test_the_hashes_can_be_skipped_and_are_then_not_computed(
    tmp_path: Path, pair: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("hash_files was called")

    monkeypatch.setattr(merge_ckpt, "hash_files", must_not_run)
    result, _ = merge(tmp_path, pair, hash_sources=False)
    assert [s.sha256 for s in result.recipe.sources] == [None, None]


def test_the_same_request_twice_gives_the_same_file(tmp_path: Path, pair: list[Path]) -> None:
    _, one = merge(tmp_path, pair, name="one.safetensors", seed=5)
    _, two = merge(tmp_path, pair, name="two.safetensors", seed=5)
    assert one.read_bytes() == two.read_bytes()
    assert read_header(one).metadata == read_header(two).metadata


def test_the_seed_is_only_recorded(tmp_path: Path, pair: list[Path]) -> None:
    _, one = merge(tmp_path, pair, name="one.safetensors", seed=1)
    _, two = merge(tmp_path, pair, name="two.safetensors", seed=2)
    assert stored(one) == stored(two)
    assert read_header(one).metadata != read_header(two).metadata


def test_the_stats_count_what_happened(tmp_path: Path, pair: list[Path]) -> None:
    weights = weights_for(pair[0], 0.0).with_block(1, 1.0)
    result, out = merge(tmp_path, pair, weights=weights)
    in_block = len([k for k in stored(out) if ".blocks.1." in k and "llm_adapter" not in k])
    assert result.stats.blended == in_block
    assert result.stats.kept_weight_zero == len(stored(out)) - in_block
    assert result.stats.copied == 0 and result.stats.kept_unmatched == 0
    assert result.stats.reencoded == 0
    assert result.path == out


def test_the_sources_are_protected_without_being_listed(tmp_path: Path, pair: list[Path]) -> None:
    with pytest.raises(SafeWriteError, match="input files"):
        merge_checkpoints(request_for(pair), pair[1], protected=[])
    assert pair[1].stat().st_size > 0


def test_an_existing_destination_is_refused_before_the_hashes(
    tmp_path: Path, pair: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "out.safetensors").write_bytes(b"mine")

    def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("hash_files was called")

    monkeypatch.setattr(merge_ckpt, "hash_files", must_not_run)
    with pytest.raises(SafeWriteError):
        merge(tmp_path, pair)
    assert (tmp_path / "out.safetensors").read_bytes() == b"mine"


def test_an_extra_protected_file_is_not_a_destination(tmp_path: Path, pair: list[Path]) -> None:
    other = tmp_path / "keep.safetensors"
    other.write_bytes(b"keep")
    with pytest.raises(SafeWriteError):
        merge_checkpoints(request_for(pair), other, protected=[other])


def test_a_leftover_partial_is_told_and_not_deleted(tmp_path: Path, pair: list[Path]) -> None:
    old = tmp_path / "out.safetensors.0123456789abcdef.partial"
    old.write_bytes(b"x")
    result, _ = merge(tmp_path, pair)
    assert any("unfinished" in w for w in result.warnings)
    assert old.exists()


def test_progress_counts_bytes_and_never_goes_back(tmp_path: Path, pair: list[Path]) -> None:
    seen: list[tuple[int, int]] = []
    merge(tmp_path, pair, progress=lambda d, t: seen.append((d, t)))
    done = [d for d, _ in seen]
    assert done == sorted(done) and len(set(done)) == len(done)
    assert len({t for _, t in seen}) == 1
    assert seen[-1][0] == seen[-1][1]
    header = read_header(pair[0])
    assert seen[-1][1] == header.file_size + read_header(pair[1]).file_size + (
        header.file_size - 8 - header.header_size
    )


def test_cancel_while_hashing_creates_nothing(tmp_path: Path, pair: list[Path]) -> None:
    with pytest.raises(Cancelled):
        merge(tmp_path, pair, cancel=lambda: True)
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_cancel_while_writing_leaves_nothing(tmp_path: Path, pair: list[Path]) -> None:
    polls: list[int] = []

    def cancel() -> bool:
        polls.append(1)
        return len(polls) > 5

    with pytest.raises(Cancelled):
        merge(tmp_path, pair, hash_sources=False, cancel=cancel)
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_a_nan_in_b_is_a_read_error_and_nothing_is_left(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", dtype="F32")
    b = ckpt(tmp_path, "b.safetensors", seed=2, dtype="F32")
    poke_f32(b, "net.blocks.5.mlp.layer1.weight", 3, float("nan"))
    with pytest.raises(TensorReadError, match="NaN"):
        merge(tmp_path, [a, b])
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_a_nan_in_a_tensor_that_is_not_blended_is_not_read_from_b(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", dtype="F32")
    b = ckpt(tmp_path, "b.safetensors", seed=2, dtype="F32")
    poke_f32(b, "net.blocks.5.mlp.layer1.weight", 3, float("nan"))
    weights = weights_for(a, 0.5).with_block(5, 0.0)
    _, out = merge(tmp_path, [a, b], weights=weights)
    assert out.exists()


def test_an_overflow_in_the_result_is_a_typed_error(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", dtype="F32")
    b = ckpt(tmp_path, "b.safetensors", seed=2, dtype="F32")
    poke_f32(a, "net.x_embedder.proj.1.weight", 0, 3.0e38)
    poke_f32(b, "net.x_embedder.proj.1.weight", 0, -3.0e38)
    with pytest.raises(NonFiniteResult):
        merge(tmp_path, [a, b], glob=3.0)
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_a_source_that_changed_is_a_typed_error_and_nothing_is_left(
    tmp_path: Path, pair: list[Path]
) -> None:
    from anima_merger.core.io_tensor import FileChanged

    request = request_for(pair)
    pair[1].write_bytes(pair[1].read_bytes()[:-100])
    with pytest.raises(FileChanged):
        merge_checkpoints(request, tmp_path / "out.safetensors", protected=[])
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_progress_follows_the_chunks_of_the_hashes(
    tmp_path: Path, pair: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core import hashing

    monkeypatch.setattr(hashing, "CHUNK_BYTES", 8192)
    seen: list[tuple[int, int]] = []
    merge(tmp_path, pair, progress=lambda d, t: seen.append((d, t)))
    hashed = sum(read_header(p).file_size for p in pair)
    during_hashing = [d for d, _ in seen if d <= hashed]
    assert len(during_hashing) >= hashed // 8192
    done = [d for d, _ in seen]
    assert done == sorted(done) and len(set(done)) == len(done)
    assert seen[-1][0] == seen[-1][1]


def copied_warning(warnings: tuple[str, ...]) -> str | None:
    return next((w for w in warnings if "keep their stored type" in w), None)


def test_an_explicit_precision_says_how_many_copied_tensors_keep_their_type(
    tmp_path: Path,
) -> None:
    from tests.unit.remap_helpers import checkpoint_with_connector

    a = checkpoint_with_connector(tmp_path / "a.safetensors", blocks=52)
    b = ckpt(tmp_path, "b.safetensors", blocks=28, seed=2)
    result, out = merge(tmp_path, [a, b], precision=Precision.FP16)
    connector = [key for key in stored(a) if "anima_v2_connector" in key]
    text = copied_warning(result.warnings)
    assert text is not None
    assert f"{len(connector) + 3} tensors" in text
    assert "Semantic Connector" in text and "never changed" in text
    assert "fp16" in text and "BF16" in text
    assert result.stats.copied == len(connector) + 3
    assert {stored(out)[key][0] for key in connector} == {"BF16"}


def test_no_such_warning_without_a_precision_or_when_the_type_already_fits(
    tmp_path: Path,
) -> None:
    a = ckpt(tmp_path, "a.safetensors", blocks=40)
    b = ckpt(tmp_path, "b.safetensors", blocks=40, seed=2)
    kept, _ = merge(tmp_path, [a, b], name="kept.safetensors")
    same, _ = merge(tmp_path, [a, b], name="same.safetensors", precision=Precision.BF16)
    assert copied_warning(kept.warnings) is None
    assert copied_warning(same.warnings) is None


def test_the_warning_counts_only_float_tensors_whose_type_differs(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", blocks=40)
    b = ckpt(tmp_path, "b.safetensors", blocks=40, seed=2)
    result, _ = merge(tmp_path, [a, b], precision=Precision.FP32)
    text = copied_warning(result.warnings)
    assert text is not None and "3 tensors" in text


def test_a_precision_with_no_copied_tensor_has_no_such_warning(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors")
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    result, _ = merge(tmp_path, [a, b], precision=Precision.FP16)
    assert copied_warning(result.warnings) is None


def f64_checkpoint(path: Path, tiny: float | None) -> Path:
    import math
    import struct

    from tests.st_files import write_safetensors
    from tests.synthetic import checkpoint_layout

    shapes = checkpoint_layout(28)
    tensors = {key: ("F64", shape) for key, shape in shapes.items()}
    data = {}
    if tiny is not None:
        first = "net.x_embedder.proj.1.weight"
        data[first] = struct.pack("<d", tiny) * math.prod(shapes[first])
    return write_safetensors(path, tensors, data=data)


def test_f64_values_that_vanish_in_float32_are_counted_for_the_kept_tensors_too(
    tmp_path: Path,
) -> None:
    a = f64_checkpoint(tmp_path / "a.safetensors", 1e-50)  # finite in F64, zero in float32
    b = f64_checkpoint(tmp_path / "b.safetensors", None)
    result, out = merge(tmp_path, [a, b], glob=0.0, precision=Precision.FP16)
    assert any("rounded to zero" in w for w in result.warnings)
    assert {dtype for dtype, _, _ in stored(out).values()} == {"F16"}
