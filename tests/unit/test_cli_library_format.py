"""The text of the `library` command for cases the command tests do not reach easily."""

import os
import signal
from pathlib import Path

from anima_merger.cli_library import _ctrl_c_stops
from anima_merger.cli_library_format import (
    SCAN_CANCELLED,
    import_lines,
    list_lines,
    pending_lines,
    run_line,
    scan_lines,
    show_lines,
)
from anima_merger.core.blockmap.labels import read_labels
from anima_merger.library.labels_import import LabelsImport
from anima_merger.library.model import LibraryIndex, UserData
from anima_merger.library.runs import runs_of
from anima_merger.library.scan import ScanOutcome
from tests.unit.library_index_helpers import facts, file_record, run_record


def outcome(index: LibraryIndex, **more: object) -> ScanOutcome:
    values: dict[str, object] = {
        "index": index,
        "read": 0,
        "reused": 0,
        "unreadable_files": 0,
        "reattached": 0,
        "missing_folders": (),
        "unreadable_folders": (),
        "cancelled": False,
    }
    return ScanOutcome(**(values | more))  # type: ignore[arg-type]


def test_a_cancelled_scan_with_unreadable_folders_and_waiting_files_says_so() -> None:
    index = LibraryIndex(file_data=(file_record("/l/gone.safetensors", UserData(note="n")),))
    lines = scan_lines(
        outcome(index, unreadable_folders=(Path("/l/locked"),), reattached=2, cancelled=True), 0
    )
    text = "\n".join(lines)
    assert "could not be read (permissions?): /l/locked" in text
    assert "2 records of your data followed their files" in text
    assert "1 file with your data is gone" in text and lines[-1] == SCAN_CANCELLED


def test_an_unreadable_file_and_a_variant_are_marked() -> None:
    broken = LibraryIndex(files=(facts("/l/b/b.safetensors", "b", problem="damaged"),))
    (run,) = runs_of(broken)
    assert "[not readable]" in run_line(run)
    assert show_lines(run, run.shown, None)[-1] == "  Not readable as a LoRA: damaged"

    variant = LibraryIndex(files=(facts("/l/v/v.safetensors", "v", variants=("LoHa",)),))
    (run,) = runs_of(variant)
    assert "variant" in run_line(run)
    text = "\n".join(show_lines(run, run.shown, None))
    assert "Kind: LoHa (certain)" in text and "rank -, alpha -" in text
    assert "Real name" not in text and "Settings declared" not in text


def test_an_empty_library_says_to_scan() -> None:
    assert "library scan" in list_lines((), any_files=False)[0]


def test_waiting_records_show_their_data() -> None:
    index = LibraryIndex(
        runs=(run_record("/l/old", "old", data=UserData(), chosen="x.safetensors"),),
        file_data=(
            file_record(
                "/l/f.safetensors", UserData(type="style", triggers=("t",), tags=("a",), note="n")
            ),
        ),
    )
    text = "\n".join(pending_lines(index))
    assert "training old in /l/old: (chosen epoch only)" in text
    assert "file /l/f.safetensors: type style; triggers t; tags a; note 'n'" in text


def test_a_waiting_training_with_a_cover_says_so() -> None:
    covered = run_record("/l/old", "old", data=UserData()).model_copy(
        update={"cover": Path("/p/a.png")}
    )
    both = run_record("/l/two", "two", data=UserData(), chosen="x.safetensors").model_copy(
        update={"cover": Path("/p/b.png")}
    )

    text = "\n".join(pending_lines(LibraryIndex(runs=(covered, both))))

    assert "training old in /l/old: (cover only)" in text
    assert "training two in /l/two: (chosen epoch and cover only)" in text


def test_ctrl_c_asks_to_stop_and_the_old_handler_comes_back() -> None:
    before = signal.getsignal(signal.SIGINT)
    with _ctrl_c_stops() as stop:
        assert not stop()
        os.kill(os.getpid(), signal.SIGINT)
        assert stop()
    assert signal.getsignal(signal.SIGINT) is before


def test_an_import_where_every_row_matched_lists_no_row(tmp_path: Path) -> None:
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("path,type,note\n/l,style,\n", encoding="utf-8")
    report = LabelsImport(typed=1, kept=0, unused_rows=())
    assert import_lines(report, read_labels(labels_csv)) == [
        f"1 training got a type from {labels_csv}; 0 kept the type you had chosen."
    ]


def test_a_file_made_by_this_app_is_marked() -> None:
    index = LibraryIndex(
        files=(facts("/l/a/a_remap40.safetensors", "a_remap40", made_by_app=True),)
    )
    (run,) = runs_of(index)
    assert "[made by this app]" in run_line(run)
    assert any("Made by this app" in line for line in show_lines(run, run.shown, None))


def test_a_stopped_import_says_what_was_kept(tmp_path: Path) -> None:
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("path,type,note\n/l,style,\n", encoding="utf-8")
    report = LabelsImport(typed=1, kept=0, unused_rows=(), cancelled=True)
    assert import_lines(report, read_labels(labels_csv))[-1].startswith("Import stopped")
