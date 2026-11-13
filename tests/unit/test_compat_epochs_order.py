"""Reading the training metadata of an epoch and ordering the epochs from it."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from anima_merger.core.compat_epochs_meta import EpochMeta, read_epoch_meta
from anima_merger.core.compat_epochs_order import order_epochs
from anima_merger.core.compat_errors import DuplicateEpoch
from anima_merger.core.io import read_header
from anima_merger.core.safety_types import Code, Reliability
from tests.st_files import write_safetensors


def meta(folder: Path, name: str, metadata: Mapping[str, str] | None = None) -> EpochMeta:
    path = write_safetensors(folder / name, {"x": ("F32", (1,))}, dict(metadata or {}))
    return read_epoch_meta(read_header(path))


def metas(folder: Path, items: Sequence[tuple[str, Mapping[str, str]]]) -> list[EpochMeta]:
    return [meta(folder, name, data) for name, data in items]


def test_the_metadata_is_read_as_whole_numbers_and_short_texts(tmp_path: Path) -> None:
    found = meta(
        tmp_path,
        "run-000007.safetensors",
        {
            "ss_epoch": "7",
            "ss_steps": "700",
            "ss_output_name": "run",
            "ss_session_id": "123",
            "ss_training_started_at": "1700000000.5",
        },
    )
    assert (found.epoch, found.steps, found.suffix, found.stem) == (7, 700, 7, "run")
    assert (found.output_name, found.session_id, found.started_at) == ("run", "123", "1700000000.5")
    assert found.name == "run-000007.safetensors"


def test_a_file_without_a_suffix_or_metadata_has_nothing(tmp_path: Path) -> None:
    found = meta(tmp_path, "final.safetensors")
    assert (found.epoch, found.steps, found.suffix, found.stem) == (None, None, None, "final")
    assert (found.output_name, found.session_id, found.started_at) == (None, None, None)


@pytest.mark.parametrize("bad", ["abc", "-3", "9" * 40, "1.5", "", " 4", "٣"])
def test_a_bad_number_in_the_metadata_counts_as_missing(tmp_path: Path, bad: str) -> None:
    found = meta(tmp_path, "a.safetensors", {"ss_epoch": bad, "ss_steps": bad})
    assert found.epoch is None
    assert found.steps is None


def test_a_huge_or_odd_text_in_the_metadata_counts_as_missing(tmp_path: Path) -> None:
    found = meta(
        tmp_path,
        "a.safetensors",
        {"ss_output_name": "x" * 5000, "ss_session_id": "a‮b", "ss_training_started_at": ""},
    )
    assert (found.output_name, found.session_id, found.started_at) == (None, None, None)


def test_the_name_is_escaped(tmp_path: Path) -> None:
    found = meta(tmp_path, "a‮b.safetensors")
    assert "‮" not in found.name
    assert "<U+202E>" in found.name


def test_epochs_are_ordered_by_ss_epoch_whatever_the_order_given(tmp_path: Path) -> None:
    items = [(f"f{n}.safetensors", {"ss_epoch": str(n)}) for n in (3, 1, 2)]
    order = order_epochs(metas(tmp_path, items))
    assert order.indexes == (1, 2, 0)
    assert order.criterion == "ss_epoch"
    assert order.findings == ()


def test_steps_order_the_files_that_have_no_epoch(tmp_path: Path) -> None:
    items = [(f"f{s}.safetensors", {"ss_steps": str(s)}) for s in (300, 100, 200)]
    order = order_epochs(metas(tmp_path, items))
    assert (order.indexes, order.criterion) == ((1, 2, 0), "ss_steps")


def test_the_suffix_orders_and_the_file_without_it_is_the_final_one(tmp_path: Path) -> None:
    names = ["run.safetensors", "run-000002.safetensors", "run-000001.safetensors"]
    order = order_epochs(metas(tmp_path, [(n, {}) for n in names]))
    assert (order.indexes, order.criterion) == ((2, 1, 0), "file_suffix")


def test_without_any_key_the_given_order_is_kept_with_a_warning(tmp_path: Path) -> None:
    order = order_epochs(metas(tmp_path, [("b.safetensors", {}), ("a.safetensors", {})]))
    assert (order.indexes, order.criterion) == ((0, 1), "given_order")
    (finding,) = order.findings
    assert finding.code is Code.EPOCHS_ORDER_GIVEN
    assert "order you gave" in finding.message


def test_two_files_without_a_suffix_cannot_be_ordered_by_suffix(tmp_path: Path) -> None:
    names = ["a.safetensors", "b.safetensors", "run-000001.safetensors"]
    order = order_epochs(metas(tmp_path, [(n, {}) for n in names]))
    assert order.criterion == "given_order"


def test_mixed_keys_fall_back_to_the_criterion_every_file_has(tmp_path: Path) -> None:
    items = [
        ("a.safetensors", {"ss_epoch": "2", "ss_steps": "200"}),
        ("b.safetensors", {"ss_steps": "100"}),
        ("c.safetensors", {"ss_epoch": "3", "ss_steps": "300"}),
    ]
    order = order_epochs(metas(tmp_path, items))
    assert (order.indexes, order.criterion) == ((1, 0, 2), "ss_steps")


def test_mixed_keys_can_fall_back_to_the_suffix(tmp_path: Path) -> None:
    items = [
        ("run-000002.safetensors", {"ss_epoch": "2"}),
        ("run-000001.safetensors", {}),
        ("run.safetensors", {"ss_epoch": "3"}),
    ]
    order = order_epochs(metas(tmp_path, items))
    assert (order.indexes, order.criterion) == ((1, 0, 2), "file_suffix")


def test_a_bad_epoch_value_is_a_missing_key_so_the_next_criterion_is_used(tmp_path: Path) -> None:
    items = [
        ("a.safetensors", {"ss_epoch": "-1", "ss_steps": "20"}),
        ("b.safetensors", {"ss_epoch": "2", "ss_steps": "10"}),
    ]
    order = order_epochs(metas(tmp_path, items))
    assert (order.indexes, order.criterion) == ((1, 0), "ss_steps")


def test_two_files_with_the_same_epoch_are_refused_naming_both(tmp_path: Path) -> None:
    items = [(f"{n}.safetensors", {"ss_epoch": "4"}) for n in ("one", "two")]
    with pytest.raises(DuplicateEpoch, match=r"one\.safetensors.*two\.safetensors.*epoch 4"):
        order_epochs(metas(tmp_path, items))


def test_two_files_with_the_same_steps_are_refused(tmp_path: Path) -> None:
    items = [(f"{n}.safetensors", {"ss_steps": "40"}) for n in ("one", "two")]
    with pytest.raises(DuplicateEpoch, match=r"40 steps"):
        order_epochs(metas(tmp_path, items))


def test_two_files_with_the_same_suffix_are_refused(tmp_path: Path) -> None:
    folder_a, folder_b = tmp_path / "a", tmp_path / "b"
    folder_a.mkdir()
    folder_b.mkdir()
    found = [meta(folder_a, "run-000003.safetensors"), meta(folder_b, "run-000003.safetensors")]
    with pytest.raises(DuplicateEpoch, match="suffix"):
        order_epochs(found)


def test_saves_every_n_steps_inside_one_epoch_are_ordered_by_epoch_then_steps(
    tmp_path: Path,
) -> None:
    items = [
        ("a.safetensors", {"ss_epoch": "2", "ss_steps": "300"}),
        ("b.safetensors", {"ss_epoch": "2", "ss_steps": "200"}),
        ("c.safetensors", {"ss_epoch": "1", "ss_steps": "100"}),
        ("d.safetensors", {"ss_epoch": "3", "ss_steps": "400"}),
    ]
    order = order_epochs(metas(tmp_path, items))
    assert (order.indexes, order.criterion, order.findings) == ((2, 1, 0, 3), "ss_epoch", ())


def test_the_same_epoch_and_the_same_steps_are_refused_naming_both_values(tmp_path: Path) -> None:
    items = [(f"{n}.safetensors", {"ss_epoch": "4", "ss_steps": "100"}) for n in ("one", "two")]
    with pytest.raises(
        DuplicateEpoch, match=r"'one\.safetensors' and 'two\.safetensors'.*epoch 4, 100 steps"
    ):
        order_epochs(metas(tmp_path, items))


def test_the_same_epoch_is_refused_when_only_some_files_have_steps(tmp_path: Path) -> None:
    items = [
        ("one.safetensors", {"ss_epoch": "4", "ss_steps": "100"}),
        ("two.safetensors", {"ss_epoch": "4"}),
    ]
    with pytest.raises(DuplicateEpoch, match=r"same epoch \(epoch 4\)"):
        order_epochs(metas(tmp_path, items))


def test_steps_that_do_not_rise_with_the_epoch_give_a_warning_naming_both_files(
    tmp_path: Path,
) -> None:
    items = [
        ("late.safetensors", {"ss_epoch": "5", "ss_steps": "2000"}),
        ("early.safetensors", {"ss_epoch": "4", "ss_steps": "3000"}),
    ]
    order = order_epochs(metas(tmp_path, items))
    assert (order.indexes, order.criterion) == ((1, 0), "ss_epoch")
    (finding,) = order.findings
    assert finding.code is Code.EPOCHS_STEPS_NOT_RISING
    assert finding.reliability is Reliability.PROBABLE
    assert "'early.safetensors' is epoch 4 at 3000 steps" in finding.message
    assert "'late.safetensors' is epoch 5 at 2000 steps" in finding.message
    assert "resumed" in finding.message
    assert "per epoch" in finding.message


def test_equal_steps_in_two_epochs_also_give_the_warning(tmp_path: Path) -> None:
    items = [(f"e{n}.safetensors", {"ss_epoch": str(n), "ss_steps": "500"}) for n in (1, 2)]
    (finding,) = order_epochs(metas(tmp_path, items)).findings
    assert finding.code is Code.EPOCHS_STEPS_NOT_RISING


def test_rising_steps_or_missing_steps_give_no_warning(tmp_path: Path) -> None:
    rising = [(f"r{n}.safetensors", {"ss_epoch": str(n), "ss_steps": str(n * 100)}) for n in (1, 2)]
    assert order_epochs(metas(tmp_path, rising)).findings == ()
    partial = [
        ("p1.safetensors", {"ss_epoch": "1", "ss_steps": "900"}),
        ("p2.safetensors", {"ss_epoch": "2"}),
    ]
    assert order_epochs(metas(tmp_path, partial)).findings == ()
