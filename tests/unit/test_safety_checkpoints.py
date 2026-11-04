"""Checks between checkpoints: shapes, generations, the same file, the connector."""

import os
from pathlib import Path

import pytest

from anima_merger.core.safety import (
    Code,
    Level,
    Reliability,
    check_checkpoints,
    check_distinct_files,
)
from tests.unit.safety_helpers import WIDER, checkpoint, codes
from tests.unit.weights_helpers import BLOCK_COUNTS, advice_smoke_check


def test_nothing_to_compare_gives_no_findings(tmp_path: Path) -> None:
    assert check_checkpoints([]).findings == ()
    assert check_checkpoints([checkpoint(tmp_path)]).findings == ()


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_two_compatible_checkpoints_of_one_generation_are_clean(
    tmp_path: Path, blocks: int
) -> None:
    one = checkpoint(tmp_path, blocks, name="a.safetensors")
    two = checkpoint(tmp_path, blocks, name="b.safetensors")
    assert check_checkpoints([one, two]).findings == ()


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_different_tensor_shapes_are_an_error_that_names_keys_and_sizes(
    tmp_path: Path, blocks: int
) -> None:
    one = checkpoint(tmp_path, blocks, name="a.safetensors")
    two = checkpoint(tmp_path, blocks, name="b.safetensors", dims=WIDER)
    report = check_checkpoints([one, two])
    (found,) = report.errors
    assert found.code is Code.SHAPES_DIFFER
    assert found.reliability is Reliability.CERTAIN
    assert "(for example" in found.message
    assert "blocks." in found.message
    assert "hidden width" in found.message
    assert "b.safetensors" in found.message
    assert advice_smoke_check(found.message)
    with pytest.raises(Exception, match="hidden width"):
        report.raise_if_errors()


def test_shapes_are_compared_against_every_other_checkpoint(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 28, name="a.safetensors")
    ok = checkpoint(tmp_path, 28, name="b.safetensors")
    bad = checkpoint(tmp_path, 28, name="c.safetensors", dims=WIDER)
    report = check_checkpoints([one, ok, bad])
    assert len(report.errors) == 1
    assert "c.safetensors" in report.errors[0].message


@pytest.mark.parametrize(("small", "large"), [(28, 40), (28, 52), (40, 52)])
def test_the_larger_model_as_a_warns_that_the_mapping_is_known_but_unverified(
    tmp_path: Path, small: int, large: int
) -> None:
    big = checkpoint(tmp_path, large, name="large.safetensors")
    little = checkpoint(tmp_path, small, name="small.safetensors")
    report = check_checkpoints([big, little])
    assert report.errors == ()
    (found,) = report.warnings
    assert found.code is Code.GENERATIONS_DIFFER
    assert found.reliability is Reliability.TO_VERIFY
    text = found.message
    assert f"{small} blocks" in text and f"{large} blocks" in text
    assert "model A is 'large.safetensors'" in text
    assert "known" in text and "not verified" in text
    assert "mapped down" not in text and "Put the larger" not in text
    assert advice_smoke_check(text)


@pytest.mark.parametrize(("small", "large"), [(28, 40), (28, 52), (40, 52)])
def test_a_smaller_model_as_a_is_an_error_with_its_own_code(
    tmp_path: Path, small: int, large: int
) -> None:
    big = checkpoint(tmp_path, large, name="large.safetensors")
    little = checkpoint(tmp_path, small, name="small.safetensors")
    report = check_checkpoints([little, big])
    assert codes(report.findings) == {"larger_model_not_a"}
    (found,) = report.errors
    assert found.reliability is Reliability.CERTAIN
    assert "model A is 'small.safetensors'" in found.message
    assert "'large.safetensors'" in found.message
    assert "never mapped down" in found.message
    assert advice_smoke_check(found.message)
    with pytest.raises(Exception, match="never mapped down"):
        report.raise_if_errors()


def test_with_three_generations_a_must_be_the_largest(tmp_path: Path) -> None:
    models = {n: checkpoint(tmp_path, n, name=f"m{n}.safetensors") for n in (28, 40, 52)}
    assert codes(check_checkpoints([models[52], models[28], models[40]]).findings) == {
        "generations_differ"
    }
    assert codes(check_checkpoints([models[40], models[52], models[28]]).findings) == {
        "larger_model_not_a"
    }


def test_generations_that_differ_and_shapes_that_differ_give_both(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 28, name="a.safetensors")
    two = checkpoint(tmp_path, 40, name="b.safetensors", dims=WIDER)
    assert codes(check_checkpoints([two, one]).findings) == {
        Code.SHAPES_DIFFER,
        Code.GENERATIONS_DIFFER,
    }


def test_the_same_path_twice_is_a_warning(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 28, name="a.safetensors")
    report = check_checkpoints([one, one])
    assert codes(report.findings) == {Code.SAME_FILE_TWICE}
    (found,) = report.warnings
    assert found.level is Level.WARNING
    assert "a.safetensors" in found.message
    assert advice_smoke_check(found.message)


def test_a_link_to_the_same_file_is_found_by_samefile(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 28, name="a.safetensors")
    link = tmp_path / "link.safetensors"
    os.symlink(one.header.path, link)
    assert codes(check_distinct_files([one.header.path, link]).findings) == {Code.SAME_FILE_TWICE}


def test_different_files_with_the_same_content_are_not_the_same_file(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 28, name="a.safetensors")
    two = checkpoint(tmp_path, 28, name="b.safetensors")
    assert check_distinct_files([one.header.path, two.header.path]).findings == ()


def test_a_missing_file_falls_back_to_comparing_the_paths(tmp_path: Path) -> None:
    gone = tmp_path / "gone.safetensors"
    other = tmp_path / "other.safetensors"
    assert codes(check_distinct_files([gone, gone]).findings) == {Code.SAME_FILE_TWICE}
    assert check_distinct_files([gone, other]).findings == ()


def test_the_same_file_three_times_is_reported_once(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 28, name="a.safetensors")
    assert len(check_distinct_files([one.header.path] * 3).findings) == 1


def test_a_connector_model_with_one_without_warns_that_a_is_kept(tmp_path: Path) -> None:
    plain = checkpoint(tmp_path, 52, name="plain.safetensors")
    with_connector = checkpoint(tmp_path, 52, name="v11.safetensors", connector=True)
    for models in ([with_connector, plain], [plain, with_connector]):
        (found,) = check_checkpoints(models).warnings
        assert found.code is Code.CONNECTOR_MISMATCH
        assert "Semantic Connector" in found.message
        assert advice_smoke_check(found.message)
    first = check_checkpoints([with_connector, plain]).warnings[0].message
    second = check_checkpoints([plain, with_connector]).warnings[0].message
    assert "kept" in first
    assert "dropped" in second or "not be in" in second


def test_two_connector_models_or_none_do_not_warn(tmp_path: Path) -> None:
    one = checkpoint(tmp_path, 52, name="a.safetensors", connector=True)
    two = checkpoint(tmp_path, 52, name="b.safetensors", connector=True)
    assert check_checkpoints([one, two]).findings == ()


def test_a_connector_model_with_a_smaller_generation_warns_about_both(tmp_path: Path) -> None:
    v11 = checkpoint(tmp_path, 52, name="v11.safetensors", connector=True)
    small = checkpoint(tmp_path, 28, name="small.safetensors")
    assert codes(check_checkpoints([v11, small]).findings) == {
        Code.CONNECTOR_MISMATCH,
        Code.GENERATIONS_DIFFER,
    }
