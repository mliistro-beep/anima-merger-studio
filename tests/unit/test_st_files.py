from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from tests.st_files import write_safetensors


def test_given_bytes_are_written_at_the_tensor_offsets(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / "a.safetensors",
        {"a": ("U8", (2,)), "b": ("U8", (3,)), "c": ("U8", (1,))},
        data={"b": b"xyz", "c": b"!"},
    )
    header = read_header(path)
    raw = path.read_bytes()[8 + header.header_size :]
    assert raw == b"\x00\x00xyz!"


def test_tensors_without_data_stay_zero_filled(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"a": ("F32", (2,))}, data={})
    assert path.read_bytes().endswith(bytes(8))


def test_data_with_the_wrong_size_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'a'"):
        write_safetensors(tmp_path / "a.safetensors", {"a": ("F32", (2,))}, data={"a": b"1234"})


def test_data_for_an_unknown_tensor_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'zz'"):
        write_safetensors(tmp_path / "a.safetensors", {"a": ("U8", (1,))}, data={"zz": b"1"})
