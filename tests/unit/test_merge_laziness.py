"""The merge hands tensors to the writer one at a time, reading only what each one needs."""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from anima_merger.core.io_tensor_data import TensorReader
from tests.unit.merge_helpers import ckpt, merge

PULLS = 4


class Reads:
    def __init__(self) -> None:
        self.count = 0


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> Reads:
    counter = Reads()
    for name in ("read", "read_raw"):
        original = getattr(TensorReader, name)

        def counting(
            self: TensorReader, *args: object, _o: Callable[..., object] = original, **kw: object
        ) -> object:
            counter.count += 1
            return _o(self, *args, **kw)

        monkeypatch.setattr(TensorReader, name, counting)
    return counter


def pulling_writer(monkeypatch: pytest.MonkeyPatch, reads: Reads, seen: list[int]) -> None:
    def spy(dest: Path, plan: object, tensors: Iterator[object], **kwargs: object) -> Path:
        stream = iter(tensors)
        for _ in range(PULLS):
            next(stream)
            seen.append(reads.count)
        close = getattr(stream, "close", None)
        if close is not None:
            close()
        return dest

    monkeypatch.setattr("anima_merger.core.merge_ckpt.write_safetensors", spy)


def test_a_blended_tensor_reads_its_inputs_only_when_it_is_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: Reads
) -> None:
    paths = [ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("ab")]
    seen: list[int] = []
    pulling_writer(monkeypatch, reads, seen)
    merge(tmp_path, paths, hash_sources=False)
    assert seen == [2, 4, 6, 8]  # A and B once per tensor


def test_a_kept_tensor_reads_a_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: Reads
) -> None:
    paths = [ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("ab")]
    seen: list[int] = []
    pulling_writer(monkeypatch, reads, seen)
    merge(tmp_path, paths, hash_sources=False, glob=0.0)
    assert seen == [1, 2, 3, 4]


def test_the_sources_are_closed_when_the_writer_stops_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: Reads
) -> None:
    paths = [ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("ab")]
    closed: list[bool] = []
    original = TensorReader.read

    def watch(self: TensorReader, key: str, **kw: bool) -> object:
        closed.append(self._closed)
        return original(self, key, **kw)

    monkeypatch.setattr(TensorReader, "read", watch)
    pulling_writer(monkeypatch, reads, [])
    merge(tmp_path, paths, hash_sources=False)
    assert closed and not any(closed)


def test_the_first_pass_never_holds_more_than_one_tensor_when_it_reads_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref

    paths = [ckpt(tmp_path, f"{n}.safetensors", seed=i, dtype="F32") for i, n in enumerate("ab")]
    alive: list[weakref.ref[object]] = []
    most: list[int] = []
    original = TensorReader.read

    def watch(self: TensorReader, key: str, **kw: bool) -> object:
        most.append(sum(1 for ref in alive if ref() is not None))
        tensor = original(self, key, **kw)
        alive.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(TensorReader, "read", watch)
    merge(tmp_path, paths, method="cosine_a", hash_sources=False, glob=0.0)
    # at weight 0 only the first pass reads: A's tensor may be held while B's is read, no more
    assert most and max(most) <= 1
