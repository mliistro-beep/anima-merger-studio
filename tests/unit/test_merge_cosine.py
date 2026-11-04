"""The cosine methods: a first pass over the tensors that are blended, then the merge."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.jobs import Cancelled
from anima_merger.core.methods import cosine_range, cosine_ratio
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored
from tests.unit.merge_helpers import (
    block_of,
    ckpt,
    cosine_oracle,
    merge,
    weights_for,
    with_opposite_block,
)


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [
        ckpt(tmp_path, f"{n}.safetensors", seed=i + 11, dtype="F32") for i, n in enumerate("ab")
    ]


def expected_ratios(a: Path, b: Path, included: set[str]) -> dict[str, float]:
    ta, tb = reference_tensors(a), reference_tensors(b)
    sims = {key: cosine_oracle(ta[key], tb[key]) for key in ta if key in included}
    span = cosine_range(sims.values())
    return {key: cosine_ratio(sim, span) for key, sim in sims.items()}


@pytest.mark.parametrize("method", ["cosine_a", "cosine_b"])
def test_every_tensor_is_blended_with_its_own_ratio(
    tmp_path: Path, pair: list[Path], method: str
) -> None:
    _, out = merge(tmp_path, pair, method=method, glob=1.0)
    ratios = expected_ratios(pair[0], pair[1], set(reference_tensors(pair[0])))
    got, a, b = (reference_tensors(p) for p in (out, *pair))
    for key, k in ratios.items():
        weight = k if method == "cosine_a" else 1.0 - k
        expected = a[key].double() * (1 - weight) + b[key].double() * weight
        torch.testing.assert_close(got[key].double(), expected, rtol=1e-4, atol=1e-5)


def test_the_range_spans_every_matched_tensor_even_those_at_weight_zero(
    tmp_path: Path, pair: list[Path]
) -> None:
    weights = weights_for(pair[0], 1.0).with_range(0, 13, 0.0)
    _, out = merge(tmp_path, pair, method="cosine_a", weights=weights)
    ratios = expected_ratios(pair[0], pair[1], set(reference_tensors(pair[0])))
    got, a, b = (reference_tensors(p) for p in (out, *pair))
    for key in reference_tensors(pair[0]):
        block = block_of(key)
        if block is not None and block <= 13:
            assert torch.equal(got[key], a[key]), key  # weight 0: A, but its similarity counted
        else:
            k = ratios[key]
            expected = a[key].double() * (1 - k) + b[key].double() * k
            torch.testing.assert_close(got[key].double(), expected, rtol=1e-4, atol=1e-5)


def test_one_blocks_weight_never_changes_another_blocks_result(
    tmp_path: Path, pair: list[Path]
) -> None:
    donor = with_opposite_block(pair[0], pair[1], tmp_path / "opposite.safetensors", block=0)
    on, off = tmp_path / "on", tmp_path / "off"
    on.mkdir()
    off.mkdir()
    _, with_block = merge(on, [pair[0], donor], method="cosine_a", glob=1.0)
    zeroed = weights_for(pair[0], 1.0).with_block(0, 0.0)
    _, without = merge(off, [pair[0], donor], method="cosine_a", weights=zeroed)
    left, right = stored(with_block), stored(without)
    others = [key for key in left if block_of(key) != 0]
    assert others and all(left[key] == right[key] for key in others)
    assert all(right[key] == stored(pair[0])[key] for key in left if block_of(key) == 0)
    assert any(left[key] != right[key] for key in left if block_of(key) == 0)


def test_new_blocks_without_a_pair_stay_out_of_the_range_and_from_source_pairs_count(
    tmp_path: Path,
) -> None:
    a = ckpt(tmp_path, "a40.safetensors", blocks=40, seed=1, dtype="F32")
    b = ckpt(tmp_path, "b28.safetensors", blocks=28, seed=2, dtype="F32")
    totals: dict[str, int] = {}
    for mode in ("keep_a", "from_source"):
        folder = tmp_path / mode
        folder.mkdir()
        last: list[int] = []

        def note_total(done: int, total: int, sink: list[int] = last) -> None:
            sink.append(total)

        merge(
            folder, [a, b], method="cosine_a", hash_sources=False, new_blocks=mode,
            progress=note_total,
        )  # fmt: skip
        totals[mode] = last[-1]
    keep, source = totals["keep_a"], totals["from_source"]
    # 12 inserted blocks of the 40-block layout are read in the first pass only with from_source
    assert source > keep


def test_cosine_with_every_weight_zero_gives_a_and_needs_no_range(
    tmp_path: Path, pair: list[Path]
) -> None:
    result, out = merge(tmp_path, pair, method="cosine_a", glob=0.0)
    assert list(stored(out).items()) == list(stored(pair[0]).items())
    assert result.stats.blended == 0


def test_progress_spans_the_hashes_the_first_pass_and_the_write(
    tmp_path: Path, pair: list[Path]
) -> None:
    from anima_merger.core.io import read_header

    seen: list[tuple[int, int]] = []
    merge(tmp_path, pair, method="cosine_a", progress=lambda d, t: seen.append((d, t)))
    header_a, header_b = read_header(pair[0]), read_header(pair[1])
    data = header_a.file_size - 8 - header_a.header_size
    assert {total for _, total in seen} == {header_a.file_size + header_b.file_size + 2 * data}
    done = [d for d, _ in seen]
    assert done == sorted(done) and len(set(done)) == len(done)
    assert seen[-1][0] == seen[-1][1]
    assert any(d <= header_a.file_size + header_b.file_size + data for d in done[:-1])


def test_progress_without_hashes_and_without_a_first_pass_is_the_write_alone(
    tmp_path: Path, pair: list[Path]
) -> None:
    from anima_merger.core.io import read_header

    seen: list[tuple[int, int]] = []
    merge(tmp_path, pair, hash_sources=False, progress=lambda d, t: seen.append((d, t)))
    header = read_header(pair[0])
    assert {t for _, t in seen} == {header.file_size - 8 - header.header_size}
    assert seen[-1][0] == seen[-1][1]


def test_cancel_in_the_first_pass_leaves_nothing(tmp_path: Path, pair: list[Path]) -> None:
    polls: list[int] = []

    def cancel() -> bool:
        polls.append(1)
        return len(polls) >= 3

    with pytest.raises(Cancelled):
        merge(tmp_path, pair, method="cosine_b", hash_sources=False, cancel=cancel)
    assert len(polls) == 3
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_cancel_in_the_second_pass_leaves_nothing(tmp_path: Path, pair: list[Path]) -> None:
    polls: list[int] = []

    def cancel() -> bool:
        polls.append(1)
        return len(polls) >= 400

    with pytest.raises(Cancelled):
        merge(tmp_path, pair, method="cosine_a", hash_sources=False, cancel=cancel)
    assert len(polls) == 400
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]
