"""M1.4 review item 5: both converters hand tensors to the writer one at a time, on demand."""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import TensorReader
from anima_merger.core.lora_format.convert import convert_lora_format
from anima_merger.core.precision import Precision, convert_precision
from tests.synthetic import write_checkpoint, write_lora

PULLS = 4


class Reads:
    """Counts the calls of TensorReader.read and read_raw."""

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


def pulling_writer(
    monkeypatch: pytest.MonkeyPatch, target: str, reads: Reads, seen: list[int]
) -> None:
    """Replace the writer by one that pulls PULLS items and records the reads after each."""

    def spy(dest: Path, plan: object, tensors: Iterator[object], **kwargs: object) -> Path:
        stream = iter(tensors)
        for _ in range(PULLS):
            next(stream)
            seen.append(reads.count)
        close = getattr(stream, "close", None)
        if close is not None:
            close()
        return dest

    monkeypatch.setattr(target, spy)


def test_convert_precision_reads_one_tensor_per_item_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: Reads
) -> None:
    source = write_checkpoint(tmp_path / "c.safetensors", blocks=28, dtype="F32", values="random")
    seen: list[int] = []
    pulling_writer(monkeypatch, "anima_merger.core.precision.write_safetensors", reads, seen)
    convert_precision(
        read_header(source), tmp_path / "o.safetensors", Precision.BF16, protected=[source]
    )
    assert seen == [1, 2, 3, 4]


def test_convert_lora_format_reads_one_tensor_per_item_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reads: Reads
) -> None:
    source = write_lora(tmp_path / "l.safetensors", blocks=28, fmt="kohya", alpha=4.0)
    seen: list[int] = []
    pulling_writer(
        monkeypatch, "anima_merger.core.lora_format.convert.write_safetensors", reads, seen
    )
    convert_lora_format(read_header(source), tmp_path / "o.safetensors", "peft", protected=[source])
    assert seen == [1, 2, 3, 4]
