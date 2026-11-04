"""check_merge: everything the safety checks say, with no file created."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core import merge_ckpt
from anima_merger.core.arch import GENERATIONS, LoraNotCheckpoint, build_profile
from anima_merger.core.io import ScaledFp8File, read_header
from anima_merger.core.merge_ckpt import check_merge
from anima_merger.core.merge_errors import StoredDtypeNotSupported
from anima_merger.core.safety import Code, Level, check_output_complete
from anima_merger.core.weights import BlockCountMismatch, BlockWeights
from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, checkpoint_layout, write_checkpoint, write_lora
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.merge_helpers import ckpt, request_for, weights_for
from tests.unit.safety_helpers import codes


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("ab")]


def test_a_good_merge_has_no_findings_and_creates_nothing(tmp_path: Path, pair: list[Path]) -> None:
    report = check_merge(request_for(pair), tmp_path / "out.safetensors")
    assert report.findings == ()
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_the_same_file_twice_is_one_warning(tmp_path: Path, pair: list[Path]) -> None:
    report = check_merge(request_for([pair[0], pair[0]]))
    assert [f.code for f in report.findings] == [Code.SAME_FILE_TWICE]
    assert report.findings[0].level is Level.WARNING


def test_shapes_that_differ_are_an_error(tmp_path: Path, pair: list[Path]) -> None:
    wide = replace(TINY_DIMS, hidden=16)
    path = write_checkpoint(tmp_path / "wide.safetensors", blocks=28, dims=wide)
    report = check_merge(request_for([pair[0], path]))
    assert report.has_errors and Code.SHAPES_DIFFER in codes(report.findings)


def test_a_larger_model_that_is_not_a_is_an_error_and_no_plan_is_needed(tmp_path: Path) -> None:
    small = ckpt(tmp_path, "s.safetensors", blocks=28)
    large = ckpt(tmp_path, "l.safetensors", blocks=40)
    report = check_merge(request_for([small, large]))
    assert Code.LARGER_MODEL_NOT_A in codes(report.errors)


def test_weights_out_of_range_are_a_warning(pair: list[Path]) -> None:
    report = check_merge(request_for(pair, glob=1.5))
    assert not report.has_errors
    assert Code.WEIGHTS_OUT_OF_RANGE in codes(report.warnings)


def test_weights_of_another_generation_are_refused(tmp_path: Path, pair: list[Path]) -> None:
    other = BlockWeights(build_profile(GENERATIONS[40]))
    with pytest.raises(BlockCountMismatch):
        check_merge(request_for(pair, weights=other))


def test_the_planned_output_is_checked_for_completeness(
    pair: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[set[str]] = []
    real = check_output_complete

    def spy(profile, model_a, keys):  # type: ignore[no-untyped-def]
        seen.append(set(keys))
        return real(profile, model_a, keys)

    monkeypatch.setattr(merge_ckpt, "check_output_complete", spy)
    check_merge(request_for(pair))
    assert seen == [set(build_profile(GENERATIONS[28]).tensors)]


def test_an_unfinished_file_beside_the_destination_is_a_warning(
    tmp_path: Path, pair: list[Path]
) -> None:
    (tmp_path / "out.safetensors.0123456789abcdef.partial").write_bytes(b"x")
    report = check_merge(request_for(pair), tmp_path / "out.safetensors")
    (found,) = report.findings
    assert found.code is Code.LEFTOVER_PARTIALS and found.level is Level.WARNING
    assert "out.safetensors.0123456789abcdef.partial" in found.message
    assert "Delete" in found.message
    assert check_merge(request_for(pair)).findings == ()


def test_a_lora_is_not_a_checkpoint(tmp_path: Path, pair: list[Path]) -> None:
    lora = write_lora(tmp_path / "l.safetensors", blocks=28)
    with pytest.raises(LoraNotCheckpoint):
        check_merge(request_for([pair[0], lora]))


def test_a_scaled_fp8_source_is_refused_first(tmp_path: Path, pair: list[Path]) -> None:
    shapes = dict(checkpoint_layout(28))
    tensors = {key: ("F8_E4M3", shape) for key, shape in shapes.items()}
    tensors["net.blocks.0.mlp.layer1.scale_weight"] = ("U8", (3,))
    path = write_safetensors(tmp_path / "s.safetensors", tensors)
    with pytest.raises(ScaledFp8File):
        check_merge(request_for([pair[0], path]))
    with pytest.raises(ScaledFp8File):
        check_merge(request_for([path, pair[0]], weights=weights_for(pair[0])))


def test_a_stored_type_that_cannot_be_written_back_is_refused_when_blended(
    tmp_path: Path, pair: list[Path]
) -> None:
    wide = write_safetensors(
        tmp_path / "f64.safetensors",
        {key: ("F64", shape) for key, shape in checkpoint_layout(28).items()},
    )
    other = write_safetensors(
        tmp_path / "f64b.safetensors",
        {key: ("F64", shape) for key, shape in checkpoint_layout(28).items()},
    )
    with pytest.raises(StoredDtypeNotSupported, match="precision"):
        check_merge(request_for([wide, other]))
    assert read_header(wide)  # the same files are fine when a precision is chosen
    from anima_merger.core.precision import Precision

    assert check_merge(request_for([wide, other], precision=Precision.FP32)).findings == ()
