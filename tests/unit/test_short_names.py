"""M1.4 review item 10: names read from files are shortened in error messages."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.io_write import PlannedTensor, write_safetensors
from anima_merger.core.precision import Precision, PrecisionError, encode_tensor

LONG = "n" * (1024 * 1024)
LIMIT = 2000  # characters: a message about a 1 MiB name must stay small


def test_an_encoding_error_does_not_echo_a_huge_tensor_name() -> None:
    with pytest.raises(PrecisionError) as caught:
        encode_tensor(torch.tensor([1e6]), Precision.FP16, path=Path("/m/a.safetensors"), name=LONG)
    assert len(str(caught.value)) < LIMIT
    assert "fp16" in str(caught.value)


def test_a_non_finite_error_does_not_echo_a_huge_tensor_name() -> None:
    with pytest.raises(PrecisionError) as caught:
        encode_tensor(
            torch.tensor([float("nan")]), Precision.FP16, path=Path("/m/a.safetensors"), name=LONG
        )
    assert len(str(caught.value)) < LIMIT


def write(tmp_path: Path, plan: list[PlannedTensor], tensors: list[tuple[str, bytes]]) -> Path:
    return write_safetensors(
        tmp_path / "o.safetensors", plan, iter(tensors), metadata={}, protected=[]
    )


def test_plan_errors_do_not_echo_a_huge_name(tmp_path: Path) -> None:
    duplicate = [PlannedTensor(LONG, "U8", (1,)), PlannedTensor(LONG, "U8", (1,))]
    with pytest.raises(ValueError) as caught:
        write(tmp_path, duplicate, [])
    assert len(str(caught.value)) < LIMIT
    for plan in (
        [PlannedTensor(LONG, "NOPE", (1,))],
        [PlannedTensor(LONG, "U8", (-1,))],
        [PlannedTensor(LONG, "U8", (2**62, 2**62))],
    ):
        with pytest.raises(ValueError) as caught:
            write(tmp_path, plan, [])
        assert len(str(caught.value)) < LIMIT


def test_stream_errors_do_not_echo_a_huge_name(tmp_path: Path) -> None:
    plan = [PlannedTensor(LONG, "U8", (1,))]
    cases = [
        [],  # missing
        [("other", b"\x00")],  # not in the plan
        [(LONG, b"\x00\x00")],  # wrong size
        [(LONG, b"\x00"), (LONG + "x", b"\x00")],  # more than planned
    ]
    for tensors in cases:
        with pytest.raises(ValueError) as caught:
            write(tmp_path, plan, tensors)
        assert len(str(caught.value)) < LIMIT, tensors
    two = [PlannedTensor("a", "U8", (1,)), PlannedTensor(LONG, "U8", (1,))]
    with pytest.raises(ValueError) as caught:
        write(tmp_path, two, [(LONG, b"\x00"), ("a", b"\x00")])  # out of order
    assert len(str(caught.value)) < LIMIT


def test_short_names_keep_their_exact_repr(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'dup'"):
        write(
            tmp_path,
            [PlannedTensor("dup", "U8", (1,)), PlannedTensor("dup", "U8", (1,))],
            [],
        )
