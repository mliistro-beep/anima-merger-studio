"""The note of a fix limited to some blocks: the pair as a whole does not go to 0."""

from pathlib import Path

import pytest

from anima_merger.core.compat_fix_findings import blocks_limited_finding
from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import Code, Level, Reliability
from tests.unit.compat_fix_helpers import codes, finding_text, first_blocks, run_fix, two_loras

PATH = Path("/a/fix.safetensors")


def test_the_note_says_the_total_does_not_go_to_zero_and_is_certain() -> None:
    found = blocks_limited_finding(PATH, [3, 1])
    assert found.code is Code.FIX_BLOCKS_LIMITED
    assert found.level is Level.WARNING and found.reliability is Reliability.CERTAIN
    assert "blocks 1, 3" in found.message and "fix.safetensors" in found.message
    assert "do not go to 0 in total" in found.message
    assert "the other blocks are copied" in found.message
    assert "per block" in found.message


def test_one_block_is_said_in_the_singular() -> None:
    assert "only block 2 was" in blocks_limited_finding(PATH, [2]).message


def test_a_run_limited_to_blocks_carries_the_note_and_the_overlap_stays_above_zero(
    tmp_path: Path,
) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(4))
    report = run_fix(tmp_path, ref, fix, blocks={1}, precision=Precision.FP32)[0].report
    assert Code.FIX_BLOCKS_LIMITED in codes(report)
    assert "block 1" in finding_text(report, Code.FIX_BLOCKS_LIMITED)
    overlap = report.total.after.overlap
    assert overlap is not None and overlap > 0.01  # the note is true: the total is not 0
    block = report.by_block[1].cell.after.overlap
    assert block is not None and block < 1e-6  # the corrected block is
    assert "in the modules that were corrected" in finding_text(report, Code.FIX_OVERLAP_REMOVED)


@pytest.mark.parametrize("blocks", [None, {0, 1, 2, 3}])
def test_no_note_when_every_module_is_in_the_blocks(
    tmp_path: Path, blocks: set[int] | None
) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(4))
    report = run_fix(tmp_path, ref, fix, blocks=blocks)[0].report
    assert Code.FIX_BLOCKS_LIMITED not in codes(report)


def test_no_note_when_nothing_was_corrected_because_the_amount_is_zero(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=first_blocks(4))
    report = run_fix(tmp_path, ref, fix, blocks={1}, amount=0.0)[0].report
    assert Code.FIX_BLOCKS_LIMITED not in codes(report)
