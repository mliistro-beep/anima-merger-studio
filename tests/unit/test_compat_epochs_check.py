"""Are the files epochs of one training? Same generation, same modules; a session warning."""

from pathlib import Path

import pytest

from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.compat_errors import DuplicateEpoch, EpochsNotComparable
from anima_merger.core.safety_types import Code, Finding, Reliability
from tests.synthetic import LoraModule
from tests.unit.compat_helpers import dense_for, factors_lora, random_fn
from tests.unit.epochs_helpers import compare, entries_of, norm, write_epochs
from tests.unit.lora_merge_helpers import entry

NOT_BLOCK_3_MLP = "blocks.3.mlp.layer1"


def test_an_epoch_of_another_generation_is_refused_without_remapping(tmp_path: Path) -> None:
    small = write_epochs(tmp_path, [random_fn(1)], output_name="a")
    big = factors_lora(
        tmp_path, "big.safetensors", random_fn(2), blocks=40, metadata={"ss_epoch": "2"}
    )
    with pytest.raises(EpochsNotComparable, match=r"28 blocks.*40 blocks.*not an epoch"):
        compare([entry(small[0]), entry(big)])


def test_different_trained_modules_are_refused_naming_the_first_difference(tmp_path: Path) -> None:
    def without(module: LoraModule) -> bool:
        return module.path != NOT_BLOCK_3_MLP

    full = factors_lora(tmp_path, "full.safetensors", random_fn(1), metadata={"ss_epoch": "1"})
    part = factors_lora(
        tmp_path, "part.safetensors", random_fn(1), only=without, metadata={"ss_epoch": "2"}
    )
    with pytest.raises(
        EpochsNotComparable, match=r"blocks\.3\.mlp\.layer1.*full\.safetensors.*part\.safetensors"
    ):
        compare([entry(full), entry(part)])


def test_ranks_may_differ(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1, rank=2), metadata={"ss_epoch": "1"})
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1, rank=3), metadata={"ss_epoch": "2"})
    report = compare([entry(a), entry(b)])
    assert [r.name for r in report.epochs] == ["a.safetensors", "b.safetensors"]
    for row, path in zip(report.epochs, (a, b), strict=True):
        assert row.norm == pytest.approx(norm(dense_for(path, 1.0)), rel=1e-5)


def test_a_different_session_is_a_warning_and_the_work_goes_on(tmp_path: Path) -> None:
    paths = [
        factors_lora(
            tmp_path,
            f"s{n}.safetensors",
            random_fn(1),
            metadata={"ss_epoch": str(n), "ss_session_id": session},
        )
        for n, session in ((1, "s1"), (2, "s2"), (3, "s2"))
    ]
    report = compare(entries_of(paths))
    (finding,) = [f for f in report.findings if f.code is Code.EPOCHS_DIFFERENT_SESSION]
    assert finding.reliability is Reliability.PROBABLE
    assert "resumed" in finding.message
    assert [r.name for r in report.epochs] == ["s1.safetensors", "s2.safetensors", "s3.safetensors"]


def test_a_different_start_time_is_the_same_warning(tmp_path: Path) -> None:
    a = factors_lora(
        tmp_path,
        "a.safetensors",
        random_fn(1),
        metadata={"ss_epoch": "1", "ss_training_started_at": "10"},
    )
    b = factors_lora(
        tmp_path,
        "b.safetensors",
        random_fn(1),
        metadata={"ss_epoch": "2", "ss_training_started_at": "20"},
    )
    codes = [f.code for f in compare([entry(a), entry(b)]).findings]
    assert codes.count(Code.EPOCHS_DIFFERENT_SESSION) == 1


def test_one_session_and_missing_sessions_give_no_warning(tmp_path: Path) -> None:
    same = write_epochs(tmp_path, [random_fn(1), random_fn(1)], session="s1")
    assert Code.EPOCHS_DIFFERENT_SESSION not in [f.code for f in compare(entries_of(same)).findings]
    (tmp_path / "x").mkdir()
    none = write_epochs(tmp_path / "x", [random_fn(1), random_fn(1)], session=None)
    assert Code.EPOCHS_DIFFERENT_SESSION not in [f.code for f in compare(entries_of(none)).findings]


def test_the_same_epoch_twice_is_refused_naming_both_files(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), metadata={"ss_epoch": "2"})
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1), metadata={"ss_epoch": "2"})
    with pytest.raises(DuplicateEpoch, match=r"a\.safetensors.*b\.safetensors"):
        compare([entry(a), entry(b)])


def test_without_any_order_key_the_given_order_is_used_with_a_warning(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    report = compare([entry(b), entry(a)])
    assert report.criterion == "given_order"
    assert [r.name for r in report.epochs] == ["b.safetensors", "a.safetensors"]
    assert Code.EPOCHS_ORDER_GIVEN in [f.code for f in report.findings]


def names_findings(report: EpochsReport) -> list[Finding]:
    return [f for f in report.findings if f.code is Code.EPOCHS_DIFFERENT_NAMES]


def test_different_output_names_are_a_warning_that_names_them(tmp_path: Path) -> None:
    a = factors_lora(
        tmp_path, "a.safetensors", random_fn(1), metadata={"ss_epoch": "1", "ss_output_name": "one"}
    )
    b = factors_lora(
        tmp_path, "b.safetensors", random_fn(1), metadata={"ss_epoch": "2", "ss_output_name": "two"}
    )
    (finding,) = names_findings(compare([entry(a), entry(b)]))
    assert finding.reliability is Reliability.PROBABLE
    assert "'one'" in finding.message
    assert "'two'" in finding.message
    assert "epochs of one training" in finding.message


def test_without_an_output_name_the_file_names_without_the_suffix_are_compared(
    tmp_path: Path,
) -> None:
    a = factors_lora(tmp_path, "cat-000001.safetensors", random_fn(1), metadata={"ss_epoch": "1"})
    b = factors_lora(tmp_path, "dog-000002.safetensors", random_fn(1), metadata={"ss_epoch": "2"})
    (finding,) = names_findings(compare([entry(a), entry(b)]))
    assert "'cat'" in finding.message
    assert "'dog'" in finding.message


def test_epochs_of_one_training_give_no_names_warning(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(1), random_fn(1)])
    assert names_findings(compare(entries_of(paths))) == []
    c = factors_lora(tmp_path, "run-000009.safetensors", random_fn(1), metadata={"ss_epoch": "9"})
    d = factors_lora(tmp_path, "run.safetensors", random_fn(1), metadata={"ss_epoch": "10"})
    assert names_findings(compare([entry(c), entry(d)])) == []


def test_the_names_in_the_warning_are_escaped(tmp_path: Path) -> None:
    a = factors_lora(
        tmp_path,
        "a.safetensors",
        random_fn(1),
        metadata={"ss_epoch": "1", "ss_output_name": "x\\y"},
    )
    b = factors_lora(
        tmp_path, "b.safetensors", random_fn(1), metadata={"ss_epoch": "2", "ss_output_name": "z"}
    )
    (finding,) = names_findings(compare([entry(a), entry(b)]))
    assert "x<U+005C>y" in finding.message
