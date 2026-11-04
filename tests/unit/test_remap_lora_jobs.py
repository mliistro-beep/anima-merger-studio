"""M1.7 part A: remap_lora as a job: lazy, cancellable, safe with the files around it."""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import anima_merger.core.remap_keys as keys_module
import anima_merger.core.remap_lora_names as names_module
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import TensorReader
from anima_merger.core.jobs import Cancelled
from anima_merger.core.remap_errors import KeyCollision
from anima_merger.core.remap_keys import BlockKeyPair
from anima_merger.core.remap_lora import remap_lora
from tests.synthetic import write_lora
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored
from tests.unit.remap_helpers import remap

PULLS = 4


def lora(tmp_path: Path) -> Path:
    return write_lora(tmp_path / "a.safetensors", blocks=28, values="random", seed=4)


def test_progress_ends_at_the_total(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    remap(lora(tmp_path), "b.safetensors", 40, progress=lambda d, t: calls.append((d, t)))
    assert calls and calls[-1][0] == calls[-1][1] > 0


def test_cancel_leaves_nothing_behind(tmp_path: Path) -> None:
    source = lora(tmp_path)
    seen = {"n": 0}

    def cancel() -> bool:
        seen["n"] += 1
        return seen["n"] > 2

    with pytest.raises(Cancelled):
        remap(source, "b.safetensors", 40, cancel=cancel)
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_a_source_that_ends_early_leaves_nothing_behind(tmp_path: Path) -> None:
    source = lora(tmp_path)
    header = read_header(source)
    source.write_bytes(source.read_bytes()[:-50])
    with pytest.raises(Exception, match="changed"):
        remap_lora(header, tmp_path / "b.safetensors", 40, protected=[source])
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_an_existing_destination_is_kept(tmp_path: Path) -> None:
    source = lora(tmp_path)
    taken = tmp_path / "b.safetensors"
    taken.write_bytes(b"mine")
    with pytest.raises(SafeWriteError):
        remap(source, "b.safetensors", 40)
    assert taken.read_bytes() == b"mine"


def test_the_source_is_never_the_destination_not_even_through_a_link(tmp_path: Path) -> None:
    source = lora(tmp_path)
    link = tmp_path / "link.safetensors"
    link.symlink_to(source)
    before = source.read_bytes()
    for target in (source, link):
        with pytest.raises(SafeWriteError):
            remap_lora(read_header(source), target, 40, protected=[])
    assert source.read_bytes() == before


def test_a_protected_file_and_a_link_to_it_are_not_overwritten(tmp_path: Path) -> None:
    source = lora(tmp_path)
    other = tmp_path / "other.safetensors"
    other.write_bytes(b"mine")
    link = tmp_path / "other_link.safetensors"
    link.symlink_to(other)
    for target in (other, link):
        with pytest.raises(SafeWriteError):
            remap_lora(read_header(source), target, 40, protected=[other])
    assert other.read_bytes() == b"mine"


def test_tensors_are_read_one_per_item_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = lora(tmp_path)
    count = {"reads": 0}
    original = TensorReader.read_raw

    def counting(self: TensorReader, *args: object, **kw: object) -> object:
        count["reads"] += 1
        return original(self, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(TensorReader, "read_raw", counting)
    seen: list[int] = []

    def spy(dest: Path, plan: object, tensors: Iterator[object], **kwargs: object) -> Path:
        stream = iter(tensors)
        for _ in range(PULLS):
            next(stream)
            seen.append(count["reads"])
        close: Callable[[], None] | None = getattr(stream, "close", None)
        if close is not None:
            close()
        return dest

    monkeypatch.setattr("anima_merger.core.remap_write.write_safetensors", spy)
    remap(source, "b.safetensors", 40)
    assert seen == [1, 2, 3, 4]


def test_the_reference_library_reads_every_output_tensor(tmp_path: Path) -> None:
    _, dest = remap(lora(tmp_path), "b.safetensors", 52)
    reference = reference_tensors(dest)
    assert set(reference) == set(stored(dest))


def test_two_source_keys_can_never_get_one_output_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = lora(tmp_path)
    real = keys_module.block_key_pairs

    def collapsing(manifest: object) -> tuple[BlockKeyPair, ...]:
        pairs = real(manifest)
        first = next(p for p in pairs if not p.inserted)
        return tuple(
            BlockKeyPair(first.dest, p.source, p.inserted)
            if p.dest.endswith("q_proj.weight")
            else p
            for p in pairs
        )

    monkeypatch.setattr(names_module, "block_key_pairs", collapsing)
    with pytest.raises(KeyCollision):
        remap(source, "b.safetensors", 40)
    assert names_in_dir(tmp_path) == ["a.safetensors"]
