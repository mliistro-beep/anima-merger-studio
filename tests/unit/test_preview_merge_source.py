"""The merge made while the DiT loads: a file-like object that serves the merged tensors one at
a time, checked against what `merge_checkpoints` writes for the same request."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.io_tensor_data import open_tensors
from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import SafetyCheckFailed
from anima_merger.preview.merge_job import MergeJob, SourceStamp, merge_job_of, stamps_of
from anima_merger.preview.merge_source import (
    MergeSourceError,
    open_merged,
    tensor_from_buffer,
)
from anima_merger.preview.request import MergeUse
from tests.synthetic import write_lora
from tests.unit.merge_helpers import ckpt, merge


def job_stamps(paths: list[Path]) -> tuple[SourceStamp, ...]:
    return stamps_of(take_stamps(paths))


def job_for(
    paths: list[Path], method: str = "weighted_sum", blocks: int = 28, **more: object
) -> MergeJob:
    values: dict[str, object] = {"weights": "global=0.3"} | more
    use = MergeUse(sources=tuple(paths), method=method, **values)  # type: ignore[arg-type]
    return merge_job_of(use, blocks=blocks, stamps=job_stamps(paths))


def recorder(seen: list[tuple[int, int]]) -> Callable[[int, int], None]:
    def record(done: int, total: int) -> None:
        seen.append((done, total))

    return record


def served(job: MergeJob) -> dict[str, torch.Tensor]:
    with open_merged(job, None) as merged:
        return {key: merged.get_tensor(key) for key in merged.keys()}  # noqa: SIM118


def written(
    folder: Path,
    paths: list[Path],
    method: str = "weighted_sum",
    **options: Any,
) -> dict[str, torch.Tensor]:
    """What `merge_checkpoints` writes for the same request, read back."""
    _, dest = merge(folder, paths, method=method, precision=Precision.BF16, **options)
    header = read_header(dest)
    with open_tensors(header) as reader:
        return {key: reader.read(key) for key in header.tensors}


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, "a.safetensors", seed=1), ckpt(tmp_path, "b.safetensors", seed=2)]


def assert_same(got: dict[str, torch.Tensor], want: dict[str, torch.Tensor]) -> None:
    assert set(got) == set(want)
    for key, tensor in want.items():
        assert torch.equal(got[key].float(), tensor), key


def test_the_served_tensors_are_those_the_merge_writes(tmp_path: Path, pair: list[Path]) -> None:
    got = served(job_for(pair))

    assert_same(got, written(tmp_path, pair, glob=0.3))
    assert all(
        tensor.dtype == torch.bfloat16
        for key, tensor in got.items()
        if "blocks.0.mlp.layer1" in key
    )


def test_the_keys_are_those_of_the_merge_in_the_order_of_a(
    tmp_path: Path, pair: list[Path]
) -> None:
    with open_merged(job_for(pair), None) as merged:
        keys = merged.keys()
        for key in keys:
            merged.get_tensor(key)
    _, dest = merge(tmp_path, pair, precision=Precision.BF16)
    info = sorted(read_header(dest).tensors.values(), key=lambda item: item.data_offsets)

    assert keys == [item.name for item in info]


def test_weight_zero_gives_a_and_weight_one_gives_b(tmp_path: Path, pair: list[Path]) -> None:
    a, b = pair
    zero = served(job_for(pair, weights="global=0"))
    one = served(job_for(pair, weights="global=1"))
    name = "net.blocks.0.mlp.layer1.weight"

    with open_tensors(read_header(a)) as reader_a, open_tensors(read_header(b)) as reader_b:
        assert torch.equal(zero[name].float(), reader_a.read(name))
        assert torch.equal(one[name].float(), reader_b.read(name))


@pytest.mark.parametrize("method", ["cosine_a", "cosine_b"])
def test_a_cosine_method_runs_its_first_pass_and_matches_the_merge(
    tmp_path: Path, pair: list[Path], method: str
) -> None:
    got = served(job_for(pair, method=method, weights="global=1"))

    assert_same(got, written(tmp_path, pair, method=method, glob=1.0))


def test_three_sources_for_add_difference_match_the_merge(tmp_path: Path, pair: list[Path]) -> None:
    third = ckpt(tmp_path, "c.safetensors", seed=3)
    paths = [*pair, third]

    got = served(job_for(paths, method="add_difference", weights="global=0.4"))

    assert_same(got, written(tmp_path, paths, method="add_difference", glob=0.4))


def test_a_preset_with_bounds_and_the_blocks_of_a_larger_a_match_the_merge(tmp_path: Path) -> None:
    big = ckpt(tmp_path, "big.safetensors", blocks=40, seed=1)
    small = ckpt(tmp_path, "small.safetensors", blocks=28, seed=2)
    job = job_for([big, small], blocks=40, weights=None, preset="ramp_up", low=0.2, high=0.8)

    got = served(job)

    from anima_merger.core.arch import detect_anima
    from anima_merger.core.weights_presets import preset_weights

    weights = preset_weights(detect_anima(read_header(big)).profile, "ramp_up", low=0.2, high=0.8)
    assert_same(got, written(tmp_path, [big, small], weights=weights))


def test_the_dtype_and_the_device_asked_for_are_applied(pair: list[Path]) -> None:
    with open_merged(job_for(pair), None) as merged:
        keys = merged.keys()
        first = merged.get_tensor(keys[0], dtype=torch.float32)
        second = merged.get_tensor(keys[1], device=torch.device("cpu"))
        for key in keys[2:]:
            merged.get_tensor(key)

    assert first.dtype == torch.float32 and second.device.type == "cpu"


def test_progress_lines_count_up_to_the_total(pair: list[Path]) -> None:
    seen: list[tuple[int, int]] = []

    with open_merged(job_for(pair), recorder(seen)) as merged:
        for key in merged.keys():  # noqa: SIM118
            merged.get_tensor(key)

    assert seen and seen[-1][0] == seen[-1][1]
    assert [done for done, _ in seen] == sorted(done for done, _ in seen)
    assert len({total for _, total in seen}) == 1


def test_the_first_pass_of_a_cosine_method_counts_in_the_same_progress(pair: list[Path]) -> None:
    plain: list[tuple[int, int]] = []
    cosine: list[tuple[int, int]] = []
    for method, seen in (("weighted_sum", plain), ("cosine_a", cosine)):
        job = job_for(pair, method=method, weights="global=1")
        with open_merged(job, recorder(seen)) as merged:
            for key in merged.keys():  # noqa: SIM118
                merged.get_tensor(key)

    assert cosine[-1][1] > plain[-1][1] and cosine[-1][0] == cosine[-1][1]


def test_the_metadata_of_the_stand_in_is_empty(pair: list[Path]) -> None:
    with open_merged(job_for(pair), None) as merged:
        assert merged.metadata() == {}
        for key in merged.keys():  # noqa: SIM118
            merged.get_tensor(key)


def test_a_tensor_asked_out_of_order_is_a_bug_of_the_app(pair: list[Path]) -> None:
    with pytest.raises(MergeSourceError, match="order"), open_merged(job_for(pair), None) as merged:
        merged.get_tensor(merged.keys()[1])


def test_a_tensor_that_does_not_exist_is_refused(pair: list[Path]) -> None:
    with pytest.raises(MergeSourceError, match="order"), open_merged(job_for(pair), None) as merged:
        merged.get_tensor("nope")


def test_asking_more_than_the_model_has_is_refused(pair: list[Path]) -> None:
    with open_merged(job_for(pair), None) as merged:
        keys = merged.keys()
        for key in keys:
            merged.get_tensor(key)
        with pytest.raises(MergeSourceError, match="order"):
            merged.get_tensor(keys[-1])


def test_a_source_that_changed_while_loading_is_file_changed_at_the_end(pair: list[Path]) -> None:
    changed = pair[1]
    with pytest.raises(FileChanged), open_merged(job_for(pair), None) as merged:
        for key in merged.keys():  # noqa: SIM118
            merged.get_tensor(key)
        info = changed.stat()
        os.utime(changed, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))


def test_an_error_inside_the_block_is_not_hidden_by_the_check_of_the_sources(
    pair: list[Path],
) -> None:
    changed = pair[1]
    with pytest.raises(ZeroDivisionError), open_merged(job_for(pair), None) as merged:
        merged.get_tensor(merged.keys()[0])
        info = changed.stat()
        os.utime(changed, ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))
        1 / 0  # noqa: B018


def test_leaving_before_every_tensor_was_read_is_refused(pair: list[Path]) -> None:
    with (
        pytest.raises(MergeSourceError, match="not all"),
        open_merged(job_for(pair), None) as merged,
    ):
        merged.get_tensor(merged.keys()[0])


def test_a_block_count_other_than_the_one_the_app_read_is_refused(pair: list[Path]) -> None:
    with pytest.raises(MergeSourceError, match="40 blocks"):
        open_merged(job_for(pair, blocks=40), None)


def test_a_lora_as_a_source_is_refused_with_the_message_of_the_core(
    tmp_path: Path, pair: list[Path]
) -> None:
    lora = write_lora(tmp_path / "l.safetensors", blocks=28)

    with pytest.raises(Exception, match="LoRA"):
        open_merged(job_for([pair[0], lora]), None)


def test_checkpoints_that_cannot_be_combined_are_refused_by_the_checks_of_merge(
    tmp_path: Path, pair: list[Path]
) -> None:
    small = ckpt(tmp_path, "small.safetensors", blocks=28)
    big = ckpt(tmp_path, "big.safetensors", blocks=40)

    with pytest.raises(SafetyCheckFailed, match="blocks"):
        open_merged(job_for([small, big]), None)


@pytest.mark.parametrize(
    ("name", "dtype"),
    [
        ("F32", torch.float32),
        ("BF16", torch.bfloat16),
        ("F16", torch.float16),
        ("I64", torch.int64),
        ("I32", torch.int32),
        ("U8", torch.uint8),
        ("BOOL", torch.bool),
    ],
)
def test_a_buffer_becomes_a_tensor_of_its_shape_and_type(name: str, dtype: torch.dtype) -> None:
    source = torch.arange(6).reshape(2, 3).to(dtype)
    buffer = (
        memoryview(source.contiguous().view(torch.uint8).numpy())
        if dtype != torch.bool
        else bytes(source.to(torch.uint8).flatten().tolist())
    )

    made = tensor_from_buffer(buffer, name, (2, 3))

    assert made.dtype == dtype and made.shape == (2, 3) and torch.equal(made, source)


def test_an_empty_tensor_and_a_scalar_are_made_too() -> None:
    assert tensor_from_buffer(b"", "F32", (0, 4)).shape == (0, 4)
    assert tensor_from_buffer(bytes(4), "F32", ()).shape == ()


def test_a_tensor_that_is_made_can_be_written_to_and_does_not_share_the_buffer() -> None:
    raw = bytes(8)

    made = tensor_from_buffer(raw, "F32", (2,))
    made += 1

    assert raw == bytes(8) and made.tolist() == [1.0, 1.0]


def test_a_type_the_loader_cannot_hold_is_named() -> None:
    with pytest.raises(MergeSourceError, match="F8_E8M0"):
        tensor_from_buffer(b"\x00", "F8_E8M0", (1,))
