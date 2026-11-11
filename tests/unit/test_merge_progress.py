"""One progress line for the parts of a job: it never goes back and ends at the total."""

from anima_merger.core.merge_progress import MergeProgress


def test_a_writer_total_below_the_reserved_span_still_ends_at_the_total() -> None:
    seen: list[tuple[int, int]] = []
    meter = MergeProgress(lambda d, t: seen.append((d, t)), (10,), 20, 100)
    meter.hashed(10, 10)
    meter.scanned(20)
    for done in (0, 7, 30, 60):  # the writer's total is 60, the reserved span 100
        meter.written(done, 60)
    assert seen[-1] == (130, 130) and meter.total == 130
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    assert {t for _, t in seen} == {130}


def test_a_writer_total_equal_to_the_span_is_reported_as_it_is() -> None:
    seen: list[int] = []
    meter = MergeProgress(lambda d, t: seen.append(d), (), 0, 50)
    meter.written(17, 50)
    meter.written(50, 50)
    assert seen == [17, 50]


def test_no_progress_function_is_fine() -> None:
    meter = MergeProgress(None, (), 0, 10)
    meter.written(10, 10)
    assert meter.total == 10
