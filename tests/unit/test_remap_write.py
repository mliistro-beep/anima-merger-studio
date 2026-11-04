"""M1.7: the shared writer that renames tensors and copies their bytes."""

from pathlib import Path

import pytest

from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.remap_errors import KeyCollision, RemapError
from anima_merger.core.remap_write import write_renamed
from tests.synthetic import write_lora
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored


def source_file(tmp_path: Path) -> Path:
    return write_lora(
        tmp_path / "a.safetensors", blocks=2, fmt="peft", values="random", seed=3, dtype="F16"
    )


def renamed(tmp_path: Path, **options: object) -> tuple[Path, dict[str, str]]:
    source = source_file(tmp_path)
    header = read_header(source)
    names = {key: "x." + key for key in header.tensors}
    dest = tmp_path / "b.safetensors"
    write_renamed(header, names, dest, metadata={"k": "v"}, protected=[source], **options)  # type: ignore[arg-type]
    return dest, names


def test_names_change_and_order_dtypes_shapes_and_bytes_do_not(tmp_path: Path) -> None:
    dest, names = renamed(tmp_path)
    old, new = stored(tmp_path / "a.safetensors"), stored(dest)
    assert list(new) == [names[key] for key in old]
    assert list(new.values()) == list(old.values())
    assert dict(read_header(dest).metadata) == {"k": "v"}


def test_the_reference_library_reads_the_output(tmp_path: Path) -> None:
    dest, names = renamed(tmp_path)
    assert set(reference_tensors(dest)) == set(names.values())


def test_two_tensors_with_one_output_name_are_refused_before_writing(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    header = read_header(source)
    names = {key: "same" for key in header.tensors}
    with pytest.raises(KeyCollision, match="same"):
        write_renamed(header, names, tmp_path / "b.safetensors", metadata={}, protected=[source])
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_a_tensor_without_a_new_name_is_refused_rather_than_dropped(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    header = read_header(source)
    names = {key: key for key in list(header.tensors)[1:]}
    with pytest.raises(RemapError, match="no new name"):
        write_renamed(header, names, tmp_path / "b.safetensors", metadata={}, protected=[source])
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_progress_cancel_and_failures_leave_nothing_behind(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    header = read_header(source)
    names = {key: key for key in header.tensors}
    calls: list[tuple[int, int]] = []
    write_renamed(
        header,
        names,
        tmp_path / "ok.safetensors",
        metadata={},
        protected=[source],
        progress=lambda d, t: calls.append((d, t)),
    )
    assert calls and calls[-1][0] == calls[-1][1] > 0
    with pytest.raises(Cancelled):
        write_renamed(
            header,
            names,
            tmp_path / "c.safetensors",
            metadata={},
            protected=[source],
            cancel=lambda: True,
        )
    assert names_in_dir(tmp_path) == ["a.safetensors", "ok.safetensors"]


def test_the_source_and_protected_files_are_never_the_destination(tmp_path: Path) -> None:
    source = source_file(tmp_path)
    other = tmp_path / "other.safetensors"
    other.write_bytes(b"mine")
    header = read_header(source)
    names = {key: key for key in header.tensors}
    for target in (source, other):
        with pytest.raises(SafeWriteError):
            write_renamed(header, names, target, metadata={}, protected=[other])
    assert other.read_bytes() == b"mine"
