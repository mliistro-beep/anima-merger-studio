import dataclasses
import os
import struct
import threading
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

import anima_merger.core.io as io_module
from anima_merger.core.io import (
    MAX_HEADER_BYTES,
    MAX_RANK,
    MAX_TENSORS,
    SafetensorsHeader,
    SafetensorsHeaderError,
    TensorInfo,
    read_header,
)
from tests.st_files import (
    DTYPE_SIZES,
    write_many_empty_tensors,
    write_raw,
    write_safetensors,
    write_with_header,
    write_with_header_bytes,
)

OK_ENTRY = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}


def entry(**changes: object) -> dict[str, object]:
    return {**OK_ENTRY, **changes}


def test_max_header_bytes_is_16_mib() -> None:
    assert MAX_HEADER_BYTES == 16 * 1024 * 1024


def test_error_is_a_value_error() -> None:
    assert issubclass(SafetensorsHeaderError, ValueError)


def test_valid_file_without_metadata(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / "a.safetensors", {"w": ("F32", (2, 3)), "b": ("BF16", (4,))}
    )
    header = read_header(path)
    assert header.path == path
    assert header.file_size == path.stat().st_size
    assert header.header_size == path.stat().st_size - 8 - 24 - 8
    assert dict(header.metadata) == {}
    assert header.tensors["w"] == TensorInfo("w", "F32", (2, 3), (0, 24))
    assert header.tensors["b"] == TensorInfo("b", "BF16", (4,), (24, 32))


def test_valid_file_with_metadata(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / "a.safetensors", {"w": ("I8", (3,))}, metadata={"format": "pt", "k": "v"}
    )
    header = read_header(str(path))
    assert dict(header.metadata) == {"format": "pt", "k": "v"}
    assert list(header.tensors) == ["w"]


def test_only_metadata_and_no_tensors(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {}, metadata={"a": "b"})
    header = read_header(path)
    assert len(header.tensors) == 0
    assert dict(header.metadata) == {"a": "b"}


def test_empty_object_is_a_valid_file(tmp_path: Path) -> None:
    header = read_header(write_safetensors(tmp_path / "a.safetensors", {}))
    assert len(header.tensors) == 0


def test_scalar_tensor_has_one_element(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"s": ("F64", ())})
    assert read_header(path).tensors["s"].nbytes == 8


def test_zero_sized_tensor(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"e": ("F32", (0, 5)), "x": ("U8", (1,))})
    header = read_header(path)
    assert header.tensors["e"].nbytes == 0
    assert header.tensors["x"].data_offsets == (0, 1)


def test_header_padded_with_spaces(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"w": ("F32", (1,))}, pad_to=200)
    header = read_header(path)
    assert header.header_size == 200
    assert header.tensors["w"].nbytes == 4


def test_insertion_order_is_preserved(tmp_path: Path) -> None:
    names = ["z", "a", "m", "b.0.weight", "b.10.weight", "b.2.weight"]
    path = write_safetensors(tmp_path / "a.safetensors", {n: ("U8", (1,)) for n in names})
    assert list(read_header(path).tensors) == names


def test_order_follows_the_file_not_the_offsets(tmp_path: Path) -> None:
    header = {
        "second": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]},
        "first": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
    }
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(2))
    assert list(read_header(path).tensors) == ["second", "first"]


@pytest.mark.parametrize(("dtype", "size"), sorted(DTYPE_SIZES.items()))
def test_every_dtype_and_nbytes(tmp_path: Path, dtype: str, size: int) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"t": (dtype, (3, 2))})
    info = read_header(path).tensors["t"]
    assert info.dtype == dtype
    assert info.nbytes == 6 * size


def test_containers_are_immutable(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"w": ("F32", (1,))}, metadata={"a": "b"})
    header = read_header(path)
    assert isinstance(header.tensors, MappingProxyType)
    assert isinstance(header.metadata, MappingProxyType)
    assert isinstance(header.tensors["w"].shape, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        header.file_size = 0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        header.tensors["w"].dtype = "F16"
    with pytest.raises(TypeError):
        header.tensors["x"] = header.tensors["w"]  # type: ignore[index]


def test_header_type_is_exported() -> None:
    assert dataclasses.is_dataclass(SafetensorsHeader)


def test_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_header(tmp_path / "nope.safetensors")


def test_unicode_tensor_names(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"wé\U0001f600'; --": ("U8", (1,))})
    assert "wé\U0001f600'; --" in read_header(path).tensors


# Negative tests


@pytest.mark.parametrize("content", [b"", b"\x01\x00\x00\x00\x00\x00\x00"])
def test_file_shorter_than_8_bytes(tmp_path: Path, content: bytes) -> None:
    path = write_raw(tmp_path / "short.safetensors", content)
    with pytest.raises(SafetensorsHeaderError, match=r"short\.safetensors.*shorter than 8 bytes"):
        read_header(path)


def test_header_size_zero(tmp_path: Path) -> None:
    path = write_raw(tmp_path / "zero.safetensors", struct.pack("<Q", 0))
    with pytest.raises(SafetensorsHeaderError, match=r"zero\.safetensors.*header size is 0"):
        read_header(path)


def test_header_size_over_cap_is_rejected_without_reading(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "big.safetensors", {"w": ("F32", (1,))})
    with pytest.raises(SafetensorsHeaderError, match=r"big\.safetensors.*exceeds the limit of 10"):
        read_header(path, max_header_bytes=10)


def test_huge_declared_size_is_rejected_by_default_cap(tmp_path: Path) -> None:
    path = write_raw(tmp_path / "huge.safetensors", struct.pack("<Q", 2**63) + b"{}")
    with pytest.raises(SafetensorsHeaderError, match=r"huge\.safetensors.*exceeds the limit"):
        read_header(path)


def test_header_size_past_end_of_file(tmp_path: Path) -> None:
    path = write_with_header_bytes(tmp_path / "cut.safetensors", b"{}", declared_size=50)
    with pytest.raises(SafetensorsHeaderError, match=r"cut\.safetensors.*past the end of the file"):
        read_header(path)


def test_invalid_utf8(tmp_path: Path) -> None:
    path = write_with_header_bytes(tmp_path / "u.safetensors", b'{"a": "\xff\xfe"}')
    with pytest.raises(SafetensorsHeaderError, match=r"u\.safetensors.*not valid UTF-8"):
        read_header(path)


def test_invalid_json(tmp_path: Path) -> None:
    path = write_with_header_bytes(tmp_path / "j.safetensors", b'{"a": ')
    with pytest.raises(SafetensorsHeaderError, match=r"j\.safetensors.*not valid JSON"):
        read_header(path)


def test_deeply_nested_json_is_a_typed_error(tmp_path: Path) -> None:
    path = write_with_header_bytes(tmp_path / "n.safetensors", b"[" * 100_000)
    with pytest.raises(SafetensorsHeaderError, match=r"n\.safetensors"):
        read_header(path)


@pytest.mark.parametrize("value", [[], "text", 3, None])
def test_top_level_not_an_object(tmp_path: Path, value: object) -> None:
    path = write_with_header(tmp_path / "t.safetensors", value)
    with pytest.raises(SafetensorsHeaderError, match=r"t\.safetensors.*must be a JSON object"):
        read_header(path)


def test_duplicate_tensor_key(tmp_path: Path) -> None:
    raw = b'{"w": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}, "w": {}}'
    path = write_with_header_bytes(tmp_path / "d.safetensors", raw, bytes(1))
    with pytest.raises(SafetensorsHeaderError, match=r"d\.safetensors.*duplicate key 'w'"):
        read_header(path)


def test_duplicate_key_inside_entry(tmp_path: Path) -> None:
    raw = b'{"w": {"dtype": "U8", "dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}'
    path = write_with_header_bytes(tmp_path / "d.safetensors", raw, bytes(1))
    with pytest.raises(SafetensorsHeaderError, match=r"duplicate key 'dtype'"):
        read_header(path)


def test_metadata_not_a_dict(tmp_path: Path) -> None:
    path = write_with_header(tmp_path / "m.safetensors", {"__metadata__": ["a"]})
    with pytest.raises(SafetensorsHeaderError, match=r"m\.safetensors.*__metadata__.*object"):
        read_header(path)


@pytest.mark.parametrize("value", [1, None, ["x"], {"n": "x"}, True])
def test_metadata_value_not_a_str(tmp_path: Path, value: object) -> None:
    path = write_with_header(tmp_path / "m.safetensors", {"__metadata__": {"key": value}})
    with pytest.raises(SafetensorsHeaderError, match=r"__metadata__.*'key'.*string"):
        read_header(path)


@pytest.mark.parametrize("value", [[], "text", 3, None])
def test_entry_not_a_dict(tmp_path: Path, value: object) -> None:
    path = write_with_header(tmp_path / "e.safetensors", {"w": value})
    with pytest.raises(SafetensorsHeaderError, match=r"e\.safetensors.*tensor 'w'.*object"):
        read_header(path)


@pytest.mark.parametrize("missing", ["dtype", "shape", "data_offsets"])
def test_missing_key(tmp_path: Path, missing: str) -> None:
    bad = {k: v for k, v in OK_ENTRY.items() if k != missing}
    path = write_with_header(tmp_path / "k.safetensors", {"w": bad}, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=rf"tensor 'w'.*missing.*{missing}"):
        read_header(path)


def test_extra_key(tmp_path: Path) -> None:
    path = write_with_header(tmp_path / "k.safetensors", {"w": entry(extra=1)}, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'w'.*unexpected.*extra"):
        read_header(path)


@pytest.mark.parametrize("dtype", ["F33", "f32", "", 3, None])
def test_unknown_dtype(tmp_path: Path, dtype: object) -> None:
    path = write_with_header(tmp_path / "k.safetensors", {"w": entry(dtype=dtype)}, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'w'.*unknown dtype"):
        read_header(path)


def test_unknown_dtype_names_it(tmp_path: Path) -> None:
    path = write_with_header(tmp_path / "k.safetensors", {"w": entry(dtype="F33")}, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=r"'F33'"):
        read_header(path)


@pytest.mark.parametrize(
    "shape",
    [[-1, 2], [True, 2], [2.0], [1.5], ["2"], [None], [[2]], "2", 2, None, {"a": 1}],
)
def test_bad_shape(tmp_path: Path, shape: object) -> None:
    path = write_with_header(tmp_path / "k.safetensors", {"w": entry(shape=shape)}, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'w'.*shape"):
        read_header(path)


@pytest.mark.parametrize(
    "offsets",
    [[0], [0, 4, 8], [], [0.0, 8], [False, 8], [0, True], [-8, 0], ["0", "8"], "08", 8, None],
)
def test_bad_data_offsets(tmp_path: Path, offsets: object) -> None:
    path = write_with_header(
        tmp_path / "k.safetensors", {"w": entry(data_offsets=offsets)}, bytes(8)
    )
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'w'.*data_offsets"):
        read_header(path)


def test_begin_after_end(tmp_path: Path) -> None:
    path = write_with_header(
        tmp_path / "k.safetensors", {"w": entry(data_offsets=[8, 0])}, bytes(8)
    )
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'w'.*begin 8.*after end 0"):
        read_header(path)


def test_size_mismatch(tmp_path: Path) -> None:
    path = write_with_header(tmp_path / "k.safetensors", {"w": entry(shape=[3])}, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'w'.*8 bytes.*12 bytes"):
        read_header(path)


def test_overlap(tmp_path: Path) -> None:
    header = {
        "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]},
    }
    path = write_with_header(tmp_path / "o.safetensors", header, bytes(6))
    with pytest.raises(SafetensorsHeaderError, match=r"o\.safetensors.*tensor 'b'.*overlap"):
        read_header(path)


def test_hole_between_tensors(tmp_path: Path) -> None:
    header = {
        "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
        "b": {"dtype": "U8", "shape": [2], "data_offsets": [4, 6]},
    }
    path = write_with_header(tmp_path / "h.safetensors", header, bytes(6))
    with pytest.raises(SafetensorsHeaderError, match=r"h\.safetensors.*tensor 'b'.*hole"):
        read_header(path)


def test_hole_at_start(tmp_path: Path) -> None:
    header = {"a": {"dtype": "U8", "shape": [2], "data_offsets": [2, 4]}}
    path = write_with_header(tmp_path / "h.safetensors", header, bytes(4))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'a'.*hole"):
        read_header(path)


def test_buffer_longer_than_tensors(tmp_path: Path) -> None:
    header = {"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}
    path = write_with_header(tmp_path / "l.safetensors", header, bytes(5))
    with pytest.raises(SafetensorsHeaderError, match=r"l\.safetensors.*5 bytes.*cover 2"):
        read_header(path)


def test_no_tensors_but_data(tmp_path: Path) -> None:
    path = write_with_header(tmp_path / "l.safetensors", {}, bytes(3))
    with pytest.raises(SafetensorsHeaderError, match=r"l\.safetensors.*3 bytes.*cover 0"):
        read_header(path)


def test_file_truncated_inside_the_data(tmp_path: Path) -> None:
    full = write_safetensors(tmp_path / "full.safetensors", {"w": ("F32", (4,))})
    cut = write_raw(tmp_path / "cut.safetensors", full.read_bytes()[:-5])
    with pytest.raises(SafetensorsHeaderError, match=r"cut\.safetensors.*11 bytes.*cover 16"):
        read_header(cut)


# Security hardening (M0.2 review)

MESSAGE_LIMIT = 300


def message_without_path(exc: pytest.ExceptionInfo[SafetensorsHeaderError], path: Path) -> str:
    return str(exc.value).replace(repr(str(path)), "")


def test_limits_are_named_constants() -> None:
    assert MAX_RANK == 8
    assert MAX_TENSORS == 200_000


@pytest.mark.parametrize(
    ("dtype", "shape", "nbytes"),
    [
        ("BOOL", [7], 7),
        ("U8", [3], 3),
        ("I8", [3], 3),
        ("F8_E5M2", [5], 5),
        ("F8_E4M3", [5], 5),
        ("F8_E8M0", [5], 5),
        ("I16", [3, 2], 12),
        ("U16", [3, 2], 12),
        ("F16", [3, 2], 12),
        ("BF16", [3, 4], 24),
        ("I32", [3], 12),
        ("U32", [3], 12),
        ("F32", [2, 3], 24),
        ("F64", [2, 2], 32),
        ("I64", [2, 2], 32),
        ("U64", [2, 2], 32),
    ],
)
def test_hard_coded_nbytes_per_dtype(
    tmp_path: Path, dtype: str, shape: list[int], nbytes: int
) -> None:
    header = {"t": {"dtype": dtype, "shape": shape, "data_offsets": [0, nbytes]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(nbytes))
    assert read_header(path).tensors["t"].nbytes == nbytes


def test_dtype_table_has_exactly_the_known_dtypes() -> None:
    assert len(io_module.DTYPE_SIZES) == 16


# H1: rank, dimension and element count limits


def test_rank_at_the_limit_is_accepted(tmp_path: Path) -> None:
    header = {"t": {"dtype": "U8", "shape": [1] * MAX_RANK, "data_offsets": [0, 1]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(1))
    assert read_header(path).tensors["t"].shape == (1,) * MAX_RANK


def test_rank_over_the_limit(tmp_path: Path) -> None:
    header = {"t": {"dtype": "U8", "shape": [1] * (MAX_RANK + 1), "data_offsets": [0, 1]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(1))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 't'.*rank"):
        read_header(path)


def test_dimension_over_int64_is_rejected(tmp_path: Path) -> None:
    header = {"t": {"dtype": "U8", "shape": [2**63], "data_offsets": [0, 0]}}
    path = write_with_header(tmp_path / "a.safetensors", header)
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 't'.*dimension"):
        read_header(path)


def test_largest_dimension_with_a_zero_dimension_is_accepted(tmp_path: Path) -> None:
    header = {"t": {"dtype": "U8", "shape": [2**63 - 1, 0, 2**63 - 1], "data_offsets": [0, 0]}}
    path = write_with_header(tmp_path / "a.safetensors", header)
    assert read_header(path).tensors["t"].nbytes == 0


def test_dimension_over_int64_is_rejected_even_after_a_zero(tmp_path: Path) -> None:
    header = {"t": {"dtype": "U8", "shape": [0, 2**63], "data_offsets": [0, 0]}}
    path = write_with_header(tmp_path / "a.safetensors", header)
    with pytest.raises(SafetensorsHeaderError, match=r"safetensors': .*dimension"):
        read_header(path)


def test_element_count_over_the_buffer_stops_early(tmp_path: Path) -> None:
    header = {"t": {"dtype": "F64", "shape": [2**63 - 1] * MAX_RANK, "data_offsets": [0, 8]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 't'.*data buffer"):
        read_header(path)


def test_enormous_dimensions_do_not_hang(tmp_path: Path) -> None:
    # 300 dimensions of 4000 digits each: the product would take very long to compute.
    raw = b'{"t": {"dtype": "U8", "shape": [' + b",".join([b"1" + b"0" * 4000] * 300)
    raw += b'], "data_offsets": [0, 1]}}'
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw, bytes(1))
    result: list[BaseException] = []

    def run() -> None:
        try:
            read_header(path)
        except SafetensorsHeaderError as exc:
            result.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "read_header did not finish in time"
    assert len(result) == 1


def test_too_many_tensors(tmp_path: Path) -> None:
    path = write_many_empty_tensors(tmp_path / "many.safetensors", MAX_TENSORS + 1)
    with pytest.raises(SafetensorsHeaderError, match=r"many\.safetensors.*too many tensors"):
        read_header(path)


def test_exactly_max_tensors_is_accepted(tmp_path: Path) -> None:
    path = write_many_empty_tensors(tmp_path / "many.safetensors", MAX_TENSORS)
    assert len(read_header(path).tensors) == MAX_TENSORS


# H2: exceptions that used to leak


def test_integer_over_4300_digits_is_a_typed_error(tmp_path: Path) -> None:
    raw = b'{"t": {"dtype": "U8", "shape": [' + b"9" * 5000 + b'], "data_offsets": [0, 1]}}'
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw, bytes(1))
    with pytest.raises(SafetensorsHeaderError, match=r"a\.safetensors"):
        read_header(path)


def test_integer_of_21_digits_is_rejected_early(tmp_path: Path) -> None:
    raw = b'{"t": {"dtype": "U8", "shape": [' + b"1" * 21 + b'], "data_offsets": [0, 1]}}'
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw, bytes(1))
    with pytest.raises(SafetensorsHeaderError, match=r"safetensors': .*integer"):
        read_header(path)


def test_integer_of_20_digits_reaches_the_value_checks(tmp_path: Path) -> None:
    raw = b'{"t": {"dtype": "U8", "shape": [' + b"1" * 20 + b'], "data_offsets": [0, 1]}}'
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw, bytes(1))
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 't'.*dimension"):
        read_header(path)


@pytest.mark.parametrize("literal", [b"NaN", b"Infinity", b"-Infinity"])
def test_non_finite_constants_are_rejected(tmp_path: Path, literal: bytes) -> None:
    raw = b'{"__metadata__": {}, "x": ' + literal + b"}"
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw)
    with pytest.raises(SafetensorsHeaderError, match=r"safetensors': .*constant"):
        read_header(path)


def test_overlong_float_is_rejected_early(tmp_path: Path) -> None:
    raw = b'{"__metadata__": {"k": ' + b"1." + b"0" * 100_000 + b"}}"
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw)
    with pytest.raises(SafetensorsHeaderError, match=r"safetensors': .*float"):
        read_header(path)


def test_float_in_metadata_is_rejected(tmp_path: Path) -> None:
    path = write_with_header(tmp_path / "a.safetensors", {"__metadata__": {"k": 1.5}})
    with pytest.raises(SafetensorsHeaderError, match=r"__metadata__.*'k'.*string"):
        read_header(path)


def test_path_with_nul_byte_is_a_typed_error() -> None:
    with pytest.raises(SafetensorsHeaderError, match=r"NUL"):
        read_header("some\x00file.safetensors")


def test_directory_is_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(SafetensorsHeaderError, match=r"not a regular file"):
        read_header(tmp_path)


# M1: bounded error messages


def test_error_for_a_huge_shape_is_short(tmp_path: Path) -> None:
    count = 200_000
    raw = b'{"t": {"dtype": "U8", "shape": [' + b",".join([b"1"] * count)
    raw += b'], "data_offsets": [0, 1]}}'
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw, bytes(1))
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert len(message_without_path(info, path)) < MESSAGE_LIMIT


def test_error_for_huge_offsets_list_is_short(tmp_path: Path) -> None:
    raw = b'{"t": {"dtype": "U8", "shape": [1], "data_offsets": [' + b",".join([b"1"] * 100_000)
    raw += b"]}}"
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw, bytes(1))
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert len(message_without_path(info, path)) < MESSAGE_LIMIT


def test_error_for_a_huge_name_is_short(tmp_path: Path) -> None:
    name = "n" * 1_000_000
    header = {name: {"dtype": "F33", "shape": [1], "data_offsets": [0, 1]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(1))
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert len(message_without_path(info, path)) < MESSAGE_LIMIT


def test_error_for_a_huge_dtype_is_short(tmp_path: Path) -> None:
    header = {"t": {"dtype": "D" * 1_000_000, "shape": [1], "data_offsets": [0, 1]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(1))
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert len(message_without_path(info, path)) < MESSAGE_LIMIT


def test_error_for_a_huge_metadata_key_is_short(tmp_path: Path) -> None:
    header = {"__metadata__": {"k" * 1_000_000: 1}}
    path = write_with_header(tmp_path / "a.safetensors", header)
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert len(message_without_path(info, path)) < MESSAGE_LIMIT


def test_error_for_a_huge_duplicate_key_is_short(tmp_path: Path) -> None:
    key = ("k" * 1_000_000).encode()
    raw = b'{"' + key + b'": 1, "' + key + b'": 2}'
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw)
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert len(message_without_path(info, path)) < MESSAGE_LIMIT


def test_error_for_huge_extra_keys_is_short(tmp_path: Path) -> None:
    extra = {f"x{i}": 1 for i in range(50_000)}
    path = write_with_header(tmp_path / "a.safetensors", {"t": {**OK_ENTRY, **extra}}, bytes(8))
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert len(message_without_path(info, path)) < MESSAGE_LIMIT


def test_short_values_are_still_shown_in_full(tmp_path: Path) -> None:
    path = write_with_header(tmp_path / "a.safetensors", {"w": entry(shape=[-1, 2])}, bytes(8))
    with pytest.raises(SafetensorsHeaderError, match=r"\[-1, 2\]"):
        read_header(path)


def test_short_text_is_public_and_bounds_what_it_renders() -> None:
    from anima_merger.core.io import short_text  # noqa: PLC0415

    assert short_text("abc") == "'abc'"
    assert short_text([1, 2]) == "[1, 2]"
    assert len(short_text("x" * 10_000)) < MESSAGE_LIMIT
    assert not hasattr(io_module, "_short")


# M2: special files must not block


def run_with_timeout(path: Path, timeout: float = 5.0) -> list[BaseException]:
    outcome: list[BaseException] = []

    def run() -> None:
        try:
            read_header(path)
        except BaseException as exc:  # noqa: BLE001 - collected and asserted by the caller
            outcome.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=timeout)
    if worker.is_alive():
        # Unblock the reader stuck in open() so the thread ends, then fail the test.
        fd = os.open(path, os.O_RDWR)
        os.close(fd)
        worker.join(timeout=timeout)
        pytest.fail("read_header blocked on a special file")
    return outcome


def test_fifo_is_rejected_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe.safetensors"
    os.mkfifo(fifo)
    outcome = run_with_timeout(fifo)
    assert len(outcome) == 1
    assert isinstance(outcome[0], SafetensorsHeaderError)
    assert "not a regular file" in str(outcome[0])


def test_character_device_is_rejected() -> None:
    with pytest.raises(SafetensorsHeaderError, match=r"not a regular file"):
        read_header("/dev/null")


def test_symlink_to_a_regular_file_is_followed(tmp_path: Path) -> None:
    real = write_safetensors(tmp_path / "real.safetensors", {"w": ("U8", (2,))})
    link = tmp_path / "link.safetensors"
    link.symlink_to(real)
    assert read_header(link).tensors["w"].nbytes == 2


def test_no_file_descriptor_leaks(tmp_path: Path) -> None:
    good = write_safetensors(tmp_path / "good.safetensors", {"w": ("U8", (2,))})
    bad = write_raw(tmp_path / "bad.safetensors", b"short")
    fifo = tmp_path / "pipe.safetensors"
    os.mkfifo(fifo)
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(20):
        read_header(good)
        for broken in (bad, tmp_path, fifo):
            with pytest.raises(SafetensorsHeaderError):
                read_header(broken)
    assert len(os.listdir("/proc/self/fd")) == before


# M3: short reads


def report_size_of_1000(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make os.fstat claim a size of 1000 bytes, as if the file shrank after the stat."""
    real_fstat = os.fstat

    def bigger(fd: int) -> SimpleNamespace:
        return SimpleNamespace(st_mode=real_fstat(fd).st_mode, st_size=1000)

    monkeypatch.setattr(os, "fstat", bigger)


def test_header_shorter_than_fstat_size_is_a_truncated_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_with_header_bytes(tmp_path / "t.safetensors", b'{"a"', declared_size=50)
    report_size_of_1000(monkeypatch)
    with pytest.raises(SafetensorsHeaderError, match=r"safetensors': .*(file changed|truncated)"):
        read_header(path)


def test_prefix_shorter_than_fstat_size_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_raw(tmp_path / "t.safetensors", b"\x01\x00\x00")
    report_size_of_1000(monkeypatch)
    with pytest.raises(SafetensorsHeaderError, match=r"safetensors': .*file changed"):
        read_header(path)


# M4: tensor names and metadata text


@pytest.mark.parametrize(
    "name",
    [
        "a\u202eb",
        "a\u200bb",
        "a\x00b",
        "a\ud800b",
        "",
        "a\x1fb",
        "a\ue000b",
        "a\u0378b",
        "a\x7fb",
        "a\u00a0b",
        "a\u2028b",
        "a\u2029b",
        "a\u3000b",
        "a\nb",
    ],
    ids=[
        "bidi",
        "zero-width",
        "nul",
        "surrogate",
        "empty",
        "control",
        "private",
        "unassigned",
        "del",
        "nbsp",
        "line-separator",
        "paragraph-separator",
        "ideographic-space",
        "newline",
    ],
)
def test_unsafe_tensor_names_are_rejected(tmp_path: Path, name: str) -> None:
    header = {name: {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(1))
    with pytest.raises(SafetensorsHeaderError, match=r"a\.safetensors.*tensor name"):
        read_header(path)


@pytest.mark.parametrize(
    "name",
    ["blocks.0.attn", "a_b-c.9", "caff\u00e8.weight", "\u30e2\u30c7\u30eb.0", "a b"],
)
def test_normal_tensor_names_are_accepted(tmp_path: Path, name: str) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {name: ("U8", (1,))})
    assert name in read_header(path).tensors


def test_unsafe_name_message_does_not_contain_the_raw_character(tmp_path: Path) -> None:
    header = {"a\u202eb": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
    path = write_with_header(tmp_path / "a.safetensors", header, bytes(1))
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    assert "\u202e" not in str(info.value)


@pytest.mark.parametrize("text", ["\ud800", "x\udfffy"])
def test_lone_surrogate_in_metadata_is_rejected(tmp_path: Path, text: str) -> None:
    for metadata in ({text: "v"}, {"k": text}):
        path = write_with_header(tmp_path / "a.safetensors", {"__metadata__": metadata})
        with pytest.raises(SafetensorsHeaderError, match=r"__metadata__.*surrogate"):
            read_header(path)


def test_metadata_is_free_text(tmp_path: Path) -> None:
    metadata = {
        "ss_note\u202e": "line one\nline two\u200b <b>html</b> '; --",
        "": "empty key is fine",
        "emoji": "\U0001f600",
    }
    path = write_with_header(tmp_path / "a.safetensors", {"__metadata__": metadata})
    assert dict(read_header(path).metadata) == metadata


# L2: the path is escaped in messages


def test_path_in_messages_is_escaped(tmp_path: Path) -> None:
    path = write_raw(tmp_path / "evil\nname\x1b[31m.safetensors", b"")
    with pytest.raises(SafetensorsHeaderError) as info:
        read_header(path)
    message = str(info.value)
    assert "\n" not in message
    assert "\x1b" not in message
    assert "evil\\nname" in message


def test_span_smaller_than_the_shape_inside_the_buffer(tmp_path: Path) -> None:
    path = write_with_header(
        tmp_path / "k.safetensors", {"w": entry(data_offsets=[0, 4])}, bytes(8)
    )
    with pytest.raises(SafetensorsHeaderError, match=r"tensor 'w'.*span 4 bytes.*needs 8 bytes"):
        read_header(path)


# Second security review


def test_too_many_json_objects_stop_the_parse_early(tmp_path: Path) -> None:
    # Objects are counted while they are built, so a header full of objects is refused before
    # the whole document is in memory (and even when it is not a tensor entry).
    objects = b",".join([b"{}"] * (MAX_TENSORS + 3))
    raw = b'{"__metadata__": {"k": [' + objects + b"]}}"
    path = write_with_header_bytes(tmp_path / "a.safetensors", raw, b"")
    with pytest.raises(SafetensorsHeaderError, match=r"a\.safetensors.*too many"):
        read_header(path)


def test_path_that_cannot_be_encoded_is_a_typed_error() -> None:
    # A lone surrogate outside the surrogateescape range cannot become a file name.
    with pytest.raises(SafetensorsHeaderError, match=r"invalid path"):
        read_header("missing-\ud800.safetensors")


def test_file_is_opened_without_becoming_a_controlling_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"t": ("U8", (1,))})
    seen: list[int] = []
    real_open = os.open

    def recording_open(target: object, flags: int, *args: object) -> int:
        seen.append(flags)
        return real_open(target, flags, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", recording_open)
    read_header(path)
    assert seen and seen[0] & os.O_NOCTTY


def test_descriptor_is_closed_when_wrapping_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"t": ("U8", (1,))})

    def failing_fdopen(*args: object, **kwargs: object) -> object:
        raise MemoryError

    monkeypatch.setattr(os, "fdopen", failing_fdopen)
    before = len(os.listdir("/proc/self/fd"))
    with pytest.raises(MemoryError):
        read_header(path)
    assert len(os.listdir("/proc/self/fd")) == before
