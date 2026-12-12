"""import_labels: the types of the labels file go to the trainings that have none yet."""

from pathlib import Path

from anima_merger.core.blockmap.labels import read_labels
from anima_merger.library.labels_import import import_labels
from anima_merger.library.model import LibraryIndex, UserData
from tests.unit.library_index_helpers import facts, run_record


def labels_file(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "labels.csv"
    path.write_text("path,type,note\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_types_and_notes_go_to_trainings_without_a_type(tmp_path: Path) -> None:
    index = LibraryIndex(
        files=(
            facts("/l/@artist/a.safetensors", "a"),
            facts("/l/chars/acl/acl.safetensors", "acl"),
            facts("/l/chars/ngl/ngl.safetensors", "ngl"),
            facts("/l/free/f.safetensors", "f"),
        ),
        runs=(run_record("/l/chars/ngl", "ngl", data=UserData(type="concept", note="mine")),),
    )
    labels = read_labels(
        labels_file(
            tmp_path,
            ["/l/@artist,style,artist", "/l/chars,character,", "/l/unused,detail,"],
        )
    )
    steps: list[tuple[int, int]] = []

    updated, report = import_labels(
        index, labels, lambda path: "f" * 64, progress=lambda d, t: steps.append((d, t))
    )

    data = {(r.folder.name, r.name): r.data for r in updated.runs}
    assert data[("@artist", "a")] == UserData(type="style", note="artist")
    assert data[("acl", "acl")] == UserData(type="character")
    assert data[("ngl", "ngl")] == UserData(type="concept", note="mine")
    assert ("free", "f") not in data
    assert report.typed == 2 and report.kept == 1
    assert report.unused_rows == (Path("/l/unused"),)
    assert steps == [(1, 2), (2, 2)]


def test_a_note_written_by_the_user_is_kept(tmp_path: Path) -> None:
    index = LibraryIndex(
        files=(facts("/l/@a/a.safetensors", "a"),),
        runs=(run_record("/l/@a", "a", data=UserData(note="my note")),),
    )
    labels = read_labels(labels_file(tmp_path, ["/l/@a,style,artist"]))
    updated, report = import_labels(index, labels, lambda path: "f" * 64)
    assert updated.runs[0].data == UserData(type="style", note="my note") and report.typed == 1


def test_a_cancelled_import_keeps_the_types_given_so_far(tmp_path: Path) -> None:
    index = LibraryIndex(files=(facts("/l/a/a.safetensors", "a"), facts("/l/b/b.safetensors", "b")))
    labels = read_labels(labels_file(tmp_path, ["/l,style,"]))
    hashed: list[Path] = []

    def sha(path: Path) -> str:
        hashed.append(path)
        return "f" * 64

    updated, report = import_labels(index, labels, sha, cancel=lambda: len(hashed) >= 1)

    assert report.cancelled and report.typed == 1 and len(updated.runs) == 1
    assert updated.runs[0].data == UserData(type="style")
