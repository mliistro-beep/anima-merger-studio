"""The text encoder part of a LoRA written as a file of its own (`core.lora_te_split`)."""

import os
from pathlib import Path

import pytest

from anima_merger import __version__
from anima_merger.core import atomic_file
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect import FileKind, inspect_paths
from anima_merger.core.io import read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_te_plan import (
    STAMP_KEY,
    TeDirectoryError,
    TeNameCollision,
    TeUnsafeName,
    plan_te_parts,
    te_file_name,
)
from anima_merger.core.lora_te_split import (
    WrittenFile,
    identity_of,
    remove_written,
    write_te_parts,
)
from tests.unit.bake_helpers import make_lora
from tests.unit.conversion_helpers import names_in_dir, replace_file, stored


def _headers(*paths: Path) -> list:  # type: ignore[type-arg]
    return [read_header(p) for p in paths]


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    out = tmp_path / "te"
    out.mkdir()
    return tmp_path, out


def test_the_file_name_is_the_stem_of_the_lora_plus_te() -> None:
    assert te_file_name(Path("/x/style.v2.safetensors")) == "style.v2-te.safetensors"


@pytest.mark.parametrize("name", ["a\nb.safetensors", "a\x00b.safetensors", "a‮b.safetensors"])
def test_names_with_control_characters_are_refused(name: str) -> None:
    with pytest.raises(TeUnsafeName) as caught:
        te_file_name(Path("/x") / name)
    assert "rename" in str(caught.value).lower()


def test_a_name_without_a_stem_is_refused() -> None:
    with pytest.raises(TeUnsafeName):
        te_file_name(Path("/x/.safetensors"))


def test_only_loras_with_a_text_encoder_part_get_a_file(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    with_te = make_lora(tmp, "a.safetensors", text_encoder=True)
    without = make_lora(tmp, "b.safetensors")
    parts = plan_te_parts(_headers(with_te, without), out, protected=[])
    assert [p.dest for p in parts] == [out / "a-te.safetensors"]
    assert parts[0].module_count == 196
    assert names_in_dir(out) == []  # planning creates nothing


def test_the_same_lora_twice_is_one_file(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a.safetensors", text_encoder=True)
    assert len(plan_te_parts(_headers(lora, lora), out, protected=[])) == 1


def test_two_loras_with_the_same_stem_are_refused_before_anything_is_written(
    folders: tuple[Path, Path],
) -> None:
    tmp, out = folders
    (tmp / "one").mkdir()
    (tmp / "two").mkdir()
    first = make_lora(tmp / "one", "style.safetensors", text_encoder=True)
    second = make_lora(tmp / "two", "style.safetensors", text_encoder=True, seed=5)
    with pytest.raises(TeNameCollision) as caught:
        plan_te_parts(_headers(first, second), out, protected=[])
    assert "style-te.safetensors" in str(caught.value) and "Rename" in str(caught.value)
    assert names_in_dir(out) == []


def test_names_differing_only_in_case_collide(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    (tmp / "one").mkdir()
    first = make_lora(tmp / "one", "Style.safetensors", text_encoder=True)
    second = make_lora(tmp, "style.safetensors", text_encoder=True, seed=5)
    with pytest.raises(TeNameCollision):
        plan_te_parts(_headers(first, second), out, protected=[])


def test_the_folder_must_exist_and_be_a_folder(tmp_path: Path) -> None:
    lora = make_lora(tmp_path, "a.safetensors", text_encoder=True)
    for bad in (tmp_path / "missing", lora):
        with pytest.raises(TeDirectoryError) as caught:
            plan_te_parts(_headers(lora), bad, protected=[])
        assert "folder" in str(caught.value)


def test_an_existing_file_is_never_overwritten(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a.safetensors", text_encoder=True)
    (out / "a-te.safetensors").write_bytes(b"mine")
    with pytest.raises(SafeWriteError):
        plan_te_parts(_headers(lora), out, protected=[])
    assert (out / "a-te.safetensors").read_bytes() == b"mine"


def test_the_destination_cannot_be_a_source_or_a_protected_file(
    folders: tuple[Path, Path],
) -> None:
    tmp, out = folders
    lora = make_lora(out, "a.safetensors", text_encoder=True)
    other = make_lora(out, "a-te.safetensors")  # another source with the derived name
    with pytest.raises(SafeWriteError) as caught:
        plan_te_parts(_headers(lora, other), out, protected=[])
    assert "input" in str(caught.value).lower() or "source" in str(caught.value).lower()
    with pytest.raises(SafeWriteError):
        plan_te_parts(_headers(lora), out, protected=[out / "a-te.safetensors"])


def test_a_name_too_long_for_the_disk_is_refused(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a" * 243 + ".safetensors", text_encoder=True)
    with pytest.raises(SafeWriteError):
        plan_te_parts(_headers(lora), out, protected=[])


def test_a_file_that_is_not_a_lora_is_refused(folders: tuple[Path, Path]) -> None:
    from tests.unit.bake_helpers import make_checkpoint

    tmp, out = folders
    ckpt = make_checkpoint(tmp)
    with pytest.raises(AnimaMergerError):
        plan_te_parts(_headers(ckpt), out, protected=[])


def test_the_file_holds_exactly_the_text_encoder_tensors_byte_for_byte(
    folders: tuple[Path, Path],
) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a.safetensors", text_encoder=True, alpha=3.0, seed=9)
    (part,) = plan_te_parts(_headers(lora), out, protected=[])
    (record,) = write_te_parts([part], protected=[])
    written = record.path
    source = {k: v for k, v in stored(lora).items() if k.startswith("lora_te_")}
    assert written == out / "a-te.safetensors"
    assert stored(written) == source
    assert len(source) == 3 * 196  # down, up and alpha of every module
    assert names_in_dir(out) == ["a-te.safetensors"]


def test_the_metadata_is_the_source_one_plus_the_stamp(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    lora = make_lora(
        tmp,
        "a.safetensors",
        text_encoder=True,
        metadata={
            "ss_note": "hello",
            "sshs_legacy_hash": "abc",
            "sshs_model_hash": "def",
            "modelspec.hash_sha256": "0x1",
            "anima_merger.remapped_from_blocks": "28",
            "anima_merger.remapped_to_blocks": "40",
            "anima_merger.recipe": "{}",
            "anima_merger_other": "kept: not under the anima_merger. namespace",
        },
    )
    (part,) = plan_te_parts(_headers(lora), out, protected=[])
    (record,) = write_te_parts([part], protected=[])
    written = record.path
    metadata = dict(read_header(written).metadata)
    source = dict(read_header(lora).metadata)
    for stale in (  # the hashes describe the whole source file, the app keys are not this file's
        "sshs_legacy_hash",
        "sshs_model_hash",
        "modelspec.hash_sha256",
        "anima_merger.remapped_from_blocks",
        "anima_merger.remapped_to_blocks",
        "anima_merger.recipe",
    ):
        del source[stale]
    stamp = metadata.pop(STAMP_KEY)
    assert metadata == source
    assert "a.safetensors" in stamp and __version__ in stamp and "text encoder" in stamp


def test_inspect_classifies_the_file_as_a_lora_with_a_text_encoder_part(
    folders: tuple[Path, Path],
) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a.safetensors", text_encoder=True)
    (part,) = plan_te_parts(_headers(lora), out, protected=[])
    (record,) = write_te_parts([part], protected=[])
    written = record.path
    (report,) = inspect_paths([written]).reports
    assert report.kind is FileKind.LORA
    assert report.group == "kohya+te"


def test_a_failure_removes_the_files_already_written(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    first = make_lora(tmp, "a.safetensors", text_encoder=True)
    second = make_lora(tmp, "b.safetensors", text_encoder=True, seed=4)
    parts = plan_te_parts(_headers(first, second), out, protected=[])
    (out / "b-te.safetensors").write_bytes(b"appeared meanwhile")  # a race after planning
    with pytest.raises(SafeWriteError):
        write_te_parts(parts, protected=[])
    assert names_in_dir(out) == ["b-te.safetensors"]
    assert (out / "b-te.safetensors").read_bytes() == b"appeared meanwhile"


def test_a_cancel_removes_the_files_already_written(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    first = make_lora(tmp, "a.safetensors", text_encoder=True)
    second = make_lora(tmp, "b.safetensors", text_encoder=True, seed=4)
    parts = plan_te_parts(_headers(first, second), out, protected=[])

    def cancel() -> bool:
        return (out / "a-te.safetensors").exists()  # true once the first file is published

    with pytest.raises(Cancelled):
        write_te_parts(parts, protected=[], cancel=cancel)
    assert names_in_dir(out) == []


def test_a_file_that_cannot_be_removed_is_reported_on_the_error(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, out = folders
    first = make_lora(tmp, "a.safetensors", text_encoder=True)
    second = make_lora(tmp, "b.safetensors", text_encoder=True, seed=4)
    parts = plan_te_parts(_headers(first, second), out, protected=[])
    (out / "b-te.safetensors").write_bytes(b"x")
    real_unlink = Path.unlink

    def refuse(self: Path, missing_ok: bool = False) -> None:
        if self.name == "a-te.safetensors":
            raise PermissionError(13, "denied")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    with pytest.raises(SafeWriteError) as caught:
        write_te_parts(parts, protected=[])
    assert any("a-te.safetensors" in note and "by hand" in note for note in caught.value.__notes__)


def test_remove_written_removes_only_the_file_this_run_created(
    folders: tuple[Path, Path],
) -> None:
    _, out = folders
    mine, replaced, gone, stuck = (out / n for n in ("m", "r", "g", "s"))
    for path in (mine, replaced, stuck):
        path.write_bytes(b"x")
    files = [
        WrittenFile(mine, identity_of(mine)),
        WrittenFile(replaced, identity_of(replaced)),
        WrittenFile(gone, (1, 1, 1, 1)),
        WrittenFile(out / "dir", (1, 1, 1, 1)),
    ]
    replace_file(replaced, b"someone else")  # a new file under the same name: another inode
    (out / "dir").mkdir()  # not a regular file any more
    report = remove_written(files)
    assert not mine.exists() and replaced.read_bytes() == b"someone else"
    assert report.removed == (mine,) and report.failed == ()
    assert report.left_in_place == (replaced, out / "dir")
    assert stuck.exists()  # never listed


def test_a_file_rewritten_in_place_with_another_size_or_time_is_not_ours(
    folders: tuple[Path, Path],
) -> None:
    """A replacement may get the inode of the old file back: size and time tell them apart."""
    _, out = folders
    longer, newer = out / "longer", out / "newer"
    for path in (longer, newer):
        path.write_bytes(b"x")
    records = [WrittenFile(path, identity_of(path)) for path in (longer, newer)]
    inodes = [os.lstat(path).st_ino for path in (longer, newer)]
    longer.write_bytes(b"much longer content")  # same inode, other size
    stamp = os.lstat(newer)
    os.utime(newer, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 5_000_000_000))  # other time
    assert [os.lstat(path).st_ino for path in (longer, newer)] == inodes
    report = remove_written(records)
    assert report.removed == () and report.left_in_place == (longer, newer)
    assert longer.exists() and newer.exists()


def test_a_symlink_put_in_place_of_the_file_is_left_alone(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    target = tmp / "precious"
    target.write_bytes(b"keep")
    mine = out / "m"
    mine.write_bytes(b"x")
    record = WrittenFile(mine, identity_of(mine))
    mine.unlink()
    mine.symlink_to(target)
    report = remove_written([record])
    assert report.left_in_place == (mine,) and mine.is_symlink() and target.read_bytes() == b"keep"


def test_a_cancel_after_the_first_file_leaves_a_file_that_was_replaced(
    folders: tuple[Path, Path],
) -> None:
    tmp, out = folders
    first = make_lora(tmp, "a.safetensors", text_encoder=True)
    second = make_lora(tmp, "b.safetensors", text_encoder=True, seed=4)
    parts = plan_te_parts(_headers(first, second), out, protected=[])
    first_dest = out / "a-te.safetensors"
    swapped = {"done": False}

    def cancel() -> bool:
        if first_dest.exists() and not swapped["done"]:
            swapped["done"] = True
            replace_file(first_dest, b"someone else")
        return first_dest.exists()

    with pytest.raises(Cancelled) as caught:
        write_te_parts(parts, protected=[], cancel=cancel)
    assert first_dest.read_bytes() == b"someone else"
    assert any(
        "left in place" in note and "a-te.safetensors" in note for note in caught.value.__notes__
    )


def test_a_file_published_whose_folder_sync_then_fails_is_rolled_back_too(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a.safetensors", text_encoder=True)
    (part,) = plan_te_parts(_headers(lora), out, protected=[])

    def failing_sync(target: Path) -> None:
        assert target.exists()  # published already
        raise atomic_file._sync_error(target, OSError(5, "I/O error"))

    monkeypatch.setattr(atomic_file, "_sync_folder", failing_sync)
    with pytest.raises(SafeWriteError) as caught:
        write_te_parts([part], protected=[])
    assert "may not be safe after a crash" in str(caught.value)
    assert names_in_dir(out) == []


def test_a_sync_failure_of_the_second_file_rolls_back_the_first_too(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, out = folders
    first = make_lora(tmp, "a.safetensors", text_encoder=True)
    second = make_lora(tmp, "b.safetensors", text_encoder=True, seed=4)
    parts = plan_te_parts(_headers(first, second), out, protected=[])
    real = atomic_file._sync_folder

    def sync(target: Path) -> None:
        if target.name == "b-te.safetensors":
            raise atomic_file._sync_error(target, OSError(5, "I/O error"))
        real(target)

    monkeypatch.setattr(atomic_file, "_sync_folder", sync)
    with pytest.raises(SafeWriteError):
        write_te_parts(parts, protected=[])
    assert names_in_dir(out) == []


def test_a_name_that_fits_only_without_the_temporary_suffix_is_refused(
    folders: tuple[Path, Path],
) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a" * 220 + ".safetensors", text_encoder=True)  # 232 bytes
    with pytest.raises(SafeWriteError) as caught:
        plan_te_parts(_headers(lora), out, protected=[])  # 235 bytes + 25 for the .partial
    assert "temporary file" in str(caught.value)


@pytest.mark.parametrize("separator", ["\u2028", "\u2029"])
def test_line_and_paragraph_separators_are_refused(separator: str) -> None:
    with pytest.raises(TeUnsafeName):
        te_file_name(Path(f"/x/a{separator}b.safetensors"))


def test_names_equal_after_unicode_normalisation_collide(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    (tmp / "one").mkdir()
    composed = make_lora(tmp / "one", "caf\u00e9.safetensors", text_encoder=True)
    decomposed = make_lora(tmp, "cafe\u0301.safetensors", text_encoder=True, seed=5)
    with pytest.raises(TeNameCollision):
        plan_te_parts(_headers(composed, decomposed), out, protected=[])


def test_a_name_that_differs_from_the_output_only_in_case_is_refused(
    folders: tuple[Path, Path],
) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a.safetensors", text_encoder=True)
    with pytest.raises(TeNameCollision) as caught:
        plan_te_parts(_headers(lora), out, protected=[out / "A-TE.safetensors"])
    assert "A-TE.safetensors" in str(caught.value)
    # the same name in another folder is fine
    assert plan_te_parts(_headers(lora), out, protected=[tmp / "A-TE.safetensors"])


def test_the_data_bytes_of_a_part_are_the_size_of_its_tensors(folders: tuple[Path, Path]) -> None:
    tmp, out = folders
    lora = make_lora(tmp, "a.safetensors", text_encoder=True)
    (part,) = plan_te_parts(_headers(lora), out, protected=[])
    expected = sum(
        len(raw) for key, (_, _, raw) in stored(lora).items() if key.startswith("lora_te_")
    )
    assert part.data_bytes == expected


def test_a_file_that_vanishes_between_the_check_and_the_delete_counts_as_removed(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, out = folders
    mine = out / "m"
    mine.write_bytes(b"x")
    record = WrittenFile(mine, identity_of(mine))

    def vanished(self: Path, missing_ok: bool = False) -> None:
        raise FileNotFoundError(2, "gone")

    monkeypatch.setattr(Path, "unlink", vanished)
    report = remove_written([record])
    assert (report.removed, report.left_in_place, report.failed) == ((), (), ())
