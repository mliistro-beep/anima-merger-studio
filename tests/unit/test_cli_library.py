"""The `library` command: folders, scan, list, show, set, forget, import-labels."""

import json
import shutil
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_library
from anima_merger.cli import main
from anima_merger.core.hashing import sha256_of_file
from anima_merger.library.index_file import index_lock, load_index, save_index
from anima_merger.library.model import Anchor, RunRecord, UserData
from anima_merger.library.pictures_scan import scan_pictures
from anima_merger.library.scan import rebase_scan
from tests.unit.civitai_helpers import version_answer
from tests.unit.library_helpers import make_epoch
from tests.unit.picture_helpers import merger_texts, write_png


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch home: neither the real settings nor the real data folder."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    return tmp_path


def index_path(home: Path) -> Path:
    return home / "share" / "anima-merger-studio" / "library.json"


def loras(home: Path) -> Path:
    lib = home / "loras"
    make_epoch(lib / "acl", "acl", 1)
    make_epoch(lib / "acl", "acl", 2, final=True)
    make_epoch(lib / "ink", "ink", 1, final=True, metadata={"ss_tag_frequency": "{}"})
    return lib


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = main(["library", *args])
    out, err = capsys.readouterr()
    return code, out, err


def ready(home: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    lib = loras(home)
    assert run(capsys, "folders", "add", str(lib))[0] == 0
    assert run(capsys, "scan")[0] == 0
    return lib


def test_without_folders_the_state_says_how_to_start(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys)
    assert code == 0 and "no folders" in out and "library folders add" in out
    assert not index_path(home).exists()


def test_folders_are_added_listed_and_removed(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = loras(home)
    assert run(capsys, "folders", "add", str(lib))[0] == 0
    code, out, _ = run(capsys, "folders")
    assert code == 0 and str(lib) in out
    code, out, _ = run(capsys, "folders", "remove", str(lib))
    assert code == 0 and "removed" in out
    code, out, _ = run(capsys, "folders", "remove", str(lib))
    assert code == 0 and "not a folder of the Library" in out
    assert "no folders" in run(capsys, "folders")[1]


def test_a_relative_or_missing_folder_is_refused(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "folders", "add", str(home / "nowhere"))
    assert code == 1 and "does not exist" in err


def test_a_scan_reads_the_files_and_a_second_one_reuses_them(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = loras(home)
    run(capsys, "folders", "add", str(lib))
    code, out, _ = run(capsys, "scan")
    assert code == 0 and "3 files read" in out and "2 trainings" in out
    assert index_path(home).exists()
    code, out, _ = run(capsys, "scan")
    assert code == 0 and "0 files read" in out and "3 unchanged" in out


def test_a_scan_without_folders_says_how_to_add_one(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "scan")
    assert code == 0 and "library folders add" in out


def test_a_scan_names_missing_folders_and_unreadable_files(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = loras(home)
    (lib / "bad.safetensors").write_bytes(b"junk")
    run(capsys, "folders", "add", str(lib))
    gone = home / "gone"
    gone.mkdir()
    run(capsys, "folders", "add", str(gone))
    gone.rmdir()
    code, out, _ = run(capsys, "scan")
    assert code == 0 and "1 file could not be read" in out and str(gone) in out


def test_the_list_shows_one_line_per_training_with_filters(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    code, out, _ = run(capsys, "list")
    lines = [line for line in out.splitlines() if line.strip()]
    assert code == 0 and lines[0].startswith("acl") and "2 epochs" in lines[0]
    assert "28 blocks" in lines[0] and "acl (proposed)" in lines[0]
    assert any(line.startswith("ink") for line in lines)
    run(capsys, "set", str(lib / "ink" / "ink.safetensors"), "--type", "style")
    out = run(capsys, "list", "--type", "style")[1]
    assert "ink" in out and "acl" not in out
    assert "acl" in run(capsys, "list", "--search", "ACL")[1]
    out = run(capsys, "list", "--search", "nothing-like-this")[1]
    assert "No training matches" in out
    assert (
        "acl" in run(capsys, "list", "--blocks", "28", "--format", "kohya", "--folder", str(lib))[1]
    )


def test_show_gives_the_training_and_the_facts_of_the_file(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    code, out, _ = run(capsys, "show", str(lib / "acl" / "acl-000001.safetensors"))
    assert code == 0
    for text in (
        "Training: acl",
        "acl-000001.safetensors",
        "acl.safetensors",
        "shown",
        "Real name: ACL",
        "28 blocks",
        "kohya",
        "rank 4",
        "alpha 2",
        "Trigger words: acl (proposed",
        "ss_optimizer: AdamW8bit",
        "Type: not chosen",
    ):
        assert text in out, text


def test_show_of_a_file_outside_the_library_says_to_scan(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ready(home, capsys)
    code, _, err = run(capsys, "show", str(home / "x.safetensors"))
    assert code == 1 and "library scan" in err


def test_set_writes_on_the_training_and_show_reads_it_back(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    epoch = lib / "acl" / "acl-000001.safetensors"
    code, out, _ = run(
        capsys,
        "set",
        str(epoch),
        "--type",
        "character",
        "--triggers",
        "acl,  alice ,",
        "--tags",
        "blue, red",
        "--note",
        "my favourite",
        "--chosen",
    )
    assert code == 0 and "saved" in out
    out = run(capsys, "show", str(lib / "acl" / "acl.safetensors"))[1]
    for text in (
        "Type: character (yours)",
        "Trigger words: acl, alice (yours)",
        "Tags: blue, red",
        "Note: my favourite",
        "chosen",
    ):
        assert text in out, text
    data = json.loads(index_path(home).read_text(encoding="utf-8"))
    assert data["runs"][0]["chosen"] == "acl-000001.safetensors"

    run(capsys, "set", str(epoch), "--proposed-triggers", "--type", "none", "--no-chosen")
    out = run(capsys, "show", str(epoch))[1]
    assert "Trigger words: acl (proposed" in out and "Type: not chosen" in out


def test_set_on_one_file_only_wins_over_the_training(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    epoch = lib / "acl" / "acl-000001.safetensors"
    run(capsys, "set", str(epoch), "--note", "the training")
    run(capsys, "set", str(epoch), "--only-this-file", "--note", "this epoch", "--triggers", "")
    out = run(capsys, "show", str(epoch))[1]
    assert (
        "Note: this epoch (this file only)" in out and "Trigger words: none (this file only)" in out
    )
    assert "Note: the training" in run(capsys, "show", str(lib / "acl" / "acl.safetensors"))[1]


def test_set_refuses_values_that_cannot_be_kept(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    code, _, err = run(capsys, "set", str(lib / "acl" / "acl.safetensors"), "--note", "x\x07y")
    assert code == 1 and "note" in err


def test_set_without_changes_says_so(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lib = ready(home, capsys)
    code, out, _ = run(capsys, "set", str(lib / "acl" / "acl.safetensors"))
    assert code == 0 and "nothing to change" in out


def test_data_of_a_moved_training_follow_it_and_forget_drops_waiting_ones(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    run(capsys, "set", str(lib / "acl" / "acl.safetensors"), "--note", "travels")
    run(capsys, "set", str(lib / "ink" / "ink.safetensors"), "--note", "stays behind")
    shutil.move(lib / "acl", lib / "acl-moved")
    shutil.rmtree(lib / "ink")

    code, out, _ = run(capsys, "scan")
    assert code == 0 and "1 record of your data followed its file" in out
    assert "1 training with your data has no file" in out
    out = run(capsys, "show", str(lib / "acl-moved" / "acl.safetensors"))[1]
    assert "Note: travels" in out
    out = run(capsys, "list", "--missing")[1]
    assert "ink" in out and "stays behind" in out
    assert "waiting" in run(capsys)[1]

    code, out, _ = run(capsys, "forget", str(lib / "ink"))
    assert code == 0 and "1 forgotten" in out
    assert "nothing is waiting" in run(capsys, "list", "--missing")[1]
    assert "0 forgotten" in run(capsys, "forget", "--all")[1]


def test_import_labels_types_the_trainings(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lib = ready(home, capsys)
    labels = home / "labels.csv"
    labels.write_text(
        f"path,type,note\n{lib / 'ink'},style,artist\n{home / 'zz'},detail,\n", encoding="utf-8"
    )
    code, out, _ = run(capsys, "import-labels", str(labels))
    assert code == 0 and "1 training got a type" in out and "1 row matched no training" in out
    assert "Type: style (yours)" in run(capsys, "show", str(lib / "ink" / "ink.safetensors"))[1]


def test_a_bad_labels_file_is_an_error(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ready(home, capsys)
    labels = home / "labels.csv"
    labels.write_text("path,type,note\nrelative,style,\n", encoding="utf-8")
    code, _, err = run(capsys, "import-labels", str(labels))
    assert code == 1 and "absolute" in err


def test_the_state_counts_trainings_files_and_waiting_data(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    code, out, _ = run(capsys)
    assert code == 0 and str(lib) in out and "2 trainings, 3 files" in out


def test_a_damaged_index_is_reported_and_kept(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ready(home, capsys)
    index_path(home).write_text("{nope", encoding="utf-8")
    code, _, err = run(capsys, "scan")
    assert code == 1 and "rename" in err
    assert index_path(home).read_text(encoding="utf-8") == "{nope"


def test_choosing_an_epoch_alone_is_a_change(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    epoch = lib / "acl" / "acl-000001.safetensors"
    assert "saved" in run(capsys, "set", str(epoch), "--chosen")[1]
    assert "[shown, chosen, this file]" in run(capsys, "show", str(epoch))[1]


def test_forget_without_a_place_asks_for_all(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    run(capsys, "set", str(lib / "ink" / "ink.safetensors"), "--note", "waits")
    shutil.rmtree(lib / "ink")
    run(capsys, "scan")

    code, _, err = run(capsys, "forget")

    assert code == 1 and "--all" in err
    assert "waits" in run(capsys, "list", "--missing")[1]
    assert "1 forgotten" in run(capsys, "forget", "--all")[1]


def test_a_place_and_all_together_are_refused(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ready(home, capsys)
    code, _, err = run(capsys, "forget", str(home), "--all")
    assert code == 1 and "not both" in err


def test_a_scan_names_the_files_it_skipped(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lib = loras(home)
    shutil.copy(lib / "acl" / "acl.safetensors", lib / "acl" / "odd\tname.safetensors")
    run(capsys, "folders", "add", str(lib))
    code, out, _ = run(capsys, "scan")
    assert code == 0 and "1 file skipped" in out and "odd\\x09name.safetensors" in out
    assert "Rename it" in out


def test_words_given_twice_are_kept_once(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lib = ready(home, capsys)
    epoch = lib / "acl" / "acl.safetensors"
    run(capsys, "set", str(epoch), "--triggers", "acl, acl,alice", "--tags", "red,red")
    out = run(capsys, "show", str(epoch))[1]
    assert "Trigger words: acl, alice (yours)" in out and "Tags: red (yours)" in out


def test_a_scan_finds_the_pictures_and_show_lists_them(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = loras(home)
    write_png(lib / "acl" / "sample" / "acl_e000001_00_20261122083834_42.png")
    write_png(lib / "acl" / "acl.preview.png")
    images = home / "Pictures" / "Anima Merger Studio"
    write_png(images / "a.png", merger_texts({"acl.safetensors": None}, prompt="1girl"))
    run(capsys, "folders", "add", str(lib))

    code, out, _ = run(capsys, "scan")
    assert code == 0 and "3 pictures of the LoRAs" in out

    code, out, _ = run(capsys, "show", str(lib / "acl" / "acl-000001.safetensors"))
    assert code == 0
    assert "Pictures (3):" in out
    assert "* sample of epoch 1, seed 42 (certain):" in out
    assert "  acl.safetensors: beside the file (certain):" in out
    assert (
        "  acl.safetensors: made by Anima Merger Studio, same file name (probable), seed 42, "
        'prompt "1girl":' in out
    )
    assert str(images / "a.png") in out


def test_show_says_when_a_training_has_no_picture(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)

    _, out, _ = run(capsys, "show", str(lib / "ink" / "ink.safetensors"))

    assert "Pictures: none found" in out


def test_a_stopped_scan_does_not_look_for_pictures(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = loras(home)
    write_png(lib / "acl" / "acl.png")
    run(capsys, "folders", "add", str(lib))

    @contextmanager
    def stopped() -> Iterator[Callable[[], bool]]:
        yield lambda: True

    monkeypatch.setattr("anima_merger.cli_library._ctrl_c_stops", stopped)

    code, out, _ = run(capsys, "scan")

    assert code == 0 and "pictures of the LoRAs" not in out and "stopped" in out
    assert json.loads(index_path(home).read_text(encoding="utf-8"))["pictures"] == []


def test_a_scan_stopped_while_looking_for_pictures_keeps_the_files(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = loras(home)
    run(capsys, "folders", "add", str(lib))
    stop_after_files: list[bool] = []

    @contextmanager
    def stopped_later() -> Iterator[Callable[[], bool]]:
        yield lambda: bool(stop_after_files)

    def pictures(*args: object, **kwargs: object) -> object:
        raise AssertionError("not reached")

    real_rebase = rebase_scan

    def rebase(*args: Any, **kwargs: Any) -> Any:
        stop_after_files.append(True)
        return real_rebase(*args, **kwargs)

    monkeypatch.setattr(cli_library, "_ctrl_c_stops", stopped_later)
    monkeypatch.setattr(cli_library, "rebase_scan", rebase)
    monkeypatch.setattr(cli_library, "scan_pictures", pictures)

    code, out, _ = run(capsys, "scan")

    assert code == 0 and "3 files read" in out
    assert "Looking for pictures was stopped" in out and "Scan stopped" not in out


def _note_of(home: Path) -> str:
    runs = json.loads(index_path(home).read_text())["runs"]
    return "|".join(run["data"]["note"] for run in runs)


def test_a_note_written_while_the_pictures_are_looked_for_is_kept(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = ready(home, capsys)
    real = scan_pictures

    def meanwhile(*args: Any, **kwargs: Any) -> Any:
        assert run(capsys, "set", str(lib / "acl" / "acl.safetensors"), "--note", "mine")[0] == 0
        return real(*args, **kwargs)

    write_png(lib / "acl" / "acl.png")
    monkeypatch.setattr(cli_library, "scan_pictures", meanwhile)

    assert run(capsys, "scan")[0] == 0

    assert _note_of(home) == "mine"
    assert len(json.loads(index_path(home).read_text())["pictures"]) == 1


def test_a_note_written_while_the_labels_are_imported_is_kept(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = ready(home, capsys)
    labels = home / "labels.csv"
    labels.write_text(f"path,type,note\n{lib / 'ink'},style,\n", encoding="utf-8")
    real = cli_library._hash
    hashed: list[Path] = []

    def meanwhile(path: Path) -> str:
        hashed.append(path)
        if len(hashed) == 1:  # `set` hashes a file too
            code = run(capsys, "set", str(lib / "acl" / "acl.safetensors"), "--note", "mine")[0]
            assert code == 0
        return real(path)

    monkeypatch.setattr(cli_library, "_hash", meanwhile)

    assert run(capsys, "import-labels", str(labels))[0] == 0

    runs = {r["name"]: r["data"] for r in json.loads(index_path(home).read_text())["runs"]}
    assert runs["acl"]["note"] == "mine" and runs["ink"]["type"] == "style"
    assert hashed.count(lib / "ink" / "ink.safetensors") == 1  # not read twice


@pytest.mark.parametrize(
    "command", [("set", "FILE", "--note", "late"), ("scan",), ("forget", "--all")]
)
def test_a_change_waits_while_another_program_changes_the_library(
    home: Path, capsys: pytest.CaptureFixture[str], command: tuple[str, ...]
) -> None:
    lib = ready(home, capsys)
    args = [str(lib / "acl" / "acl.safetensors") if arg == "FILE" else arg for arg in command]
    done = threading.Event()

    def change() -> None:
        # the library command asks for signals, which only the main thread may set
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(signal, "signal", lambda *_args: None)
            main(["library", *args])
        done.set()

    with index_lock(index_path(home)):
        worker = threading.Thread(target=change)
        worker.start()
        time.sleep(0.5)
        assert not done.is_set()
    worker.join(timeout=20)
    assert done.is_set()


def test_the_chosen_epoch_follows_the_files_renamed_together(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    first = lib / "acl" / "acl-000001.safetensors"
    assert run(capsys, "set", str(first), "--chosen")[0] == 0
    for path in sorted((lib / "acl").glob("*.safetensors")):
        path.rename(path.with_name(path.name.replace("acl", "hero")))

    assert run(capsys, "scan")[0] == 0

    (record,) = json.loads(index_path(home).read_text())["runs"]
    assert record["chosen"] == "hero-000001.safetensors"


def test_no_file_is_read_while_the_scan_holds_the_library(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another program waits for the lock: a moved training written down meanwhile, whose file
    would have to be read whole to be found, waits for the next scan."""
    lib = ready(home, capsys)
    size = (lib / "ink" / "ink.safetensors").stat().st_size
    gone = RunRecord(
        folder=home / "gone",
        name="gone",
        data=UserData(note="mine"),
        anchor=Anchor(name="gone.safetensors", size=size, sha256="0" * 64),
    )
    real = scan_pictures
    read: list[Path] = []

    def hashed(path: Path) -> str:
        read.append(path)
        return "1" * 64

    def meanwhile(*args: Any, **kwargs: Any) -> Any:
        index = load_index(index_path(home))
        save_index(index_path(home), index.model_copy(update={"runs": (gone,)}))
        monkeypatch.setattr(cli_library, "_hash", hashed)
        return real(*args, **kwargs)

    monkeypatch.setattr(cli_library, "scan_pictures", meanwhile)

    assert run(capsys, "scan")[0] == 0

    assert read == [] and _note_of(home) == "mine"


def test_set_cover_chooses_a_picture_and_show_says_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = loras(home)
    sample = lib / "acl" / "sample" / "acl_e000001_00_20261122083834_42.png"
    write_png(sample)
    write_png(lib / "acl" / "acl.preview.png")
    run(capsys, "folders", "add", str(lib))
    run(capsys, "scan")
    epoch = lib / "acl" / "acl.safetensors"
    assert "Cover: automatic, beside the file" in run(capsys, "show", str(epoch))[1]

    code, out, _ = run(capsys, "set", str(epoch), "--cover", str(sample))

    assert code == 0 and "saved" in out
    assert f"Cover: yours, {sample}" in run(capsys, "show", str(epoch))[1]
    run(capsys, "set", str(epoch), "--no-cover")
    assert "Cover: automatic" in run(capsys, "show", str(epoch))[1]


def test_a_cover_that_scan_did_not_find_is_refused_with_what_to_do(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    elsewhere = home / "other.png"
    write_png(elsewhere)

    code, _, err = run(
        capsys, "set", str(lib / "acl" / "acl.safetensors"), "--cover", str(elsewhere)
    )

    assert code != 0 and "not among the pictures found by Scan" in err and "scan" in err


def test_a_cover_given_through_a_link_is_the_picture_scan_found(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = loras(home)
    picture = lib / "acl" / "acl.preview.png"
    write_png(picture)
    run(capsys, "folders", "add", str(lib))
    run(capsys, "scan")
    link = home / "link"
    link.symlink_to(lib / "acl")

    code, out, _ = run(
        capsys, "set", str(lib / "acl" / "acl.safetensors"), "--cover", str(link / picture.name)
    )

    assert code == 0 and "saved" in out
    assert (
        f"Cover: yours, {picture}" in run(capsys, "show", str(lib / "acl" / "acl.safetensors"))[1]
    )


def test_a_scan_reads_the_civitai_info_files_and_show_says_where_from(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lib = ready(home, capsys)
    final = lib / "acl" / "acl.safetensors"
    (lib / "acl" / "acl.civitai.info").write_text(
        json.dumps(version_answer(sha256_of_file(final))), encoding="utf-8"
    )
    (lib / "ink" / "ink.civitai.info").write_text("{broken", encoding="utf-8")

    code, out, _ = run(capsys, "scan")

    assert code == 0
    assert "Civitai data read from 1 .civitai.info file (no network)." in out
    assert "1 .civitai.info file could not be used" in out and "ink.civitai.info" in out
    shown = run(capsys, "show", str(final))[1]
    assert "Civitai (civitai.com, from the .civitai.info file of" in shown
    assert "Not Artists Styles" in shown
