"""find_lora_files: the .safetensors files under the Library folders, links followed safely."""

from pathlib import Path

from anima_merger.library.walk import find_lora_files


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_files_in_sub_folders_are_found_and_others_ignored(tmp_path: Path) -> None:
    a = touch(tmp_path / "lib" / "a.safetensors")
    b = touch(tmp_path / "lib" / "deep" / "er" / "B.SAFETENSORS")
    touch(tmp_path / "lib" / "c.ckpt")
    touch(tmp_path / "lib" / "d.safetensors.part0")
    touch(tmp_path / "lib" / "e.png")

    found = find_lora_files([tmp_path / "lib"])

    assert found.files == (a, b)
    assert found.missing_folders == () and found.unreadable_folders == ()


def test_a_linked_folder_is_followed_and_each_real_file_kept_once(tmp_path: Path) -> None:
    real = touch(tmp_path / "loras" / "run" / "a.safetensors")
    krita = tmp_path / "krita"
    krita.mkdir()
    (krita / "TEST").symlink_to(tmp_path / "loras" / "run")
    only_linked = touch(tmp_path / "elsewhere" / "z.safetensors")
    (krita / "Z").symlink_to(tmp_path / "elsewhere")

    found = find_lora_files([krita, tmp_path / "loras"])

    assert found.files == (krita / "Z" / "z.safetensors", real)
    assert only_linked.exists()


def test_a_folder_link_loop_ends(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    a = touch(lib / "a.safetensors")
    (lib / "loop").symlink_to(lib)

    assert find_lora_files([lib]).files == (a,)


def test_a_file_link_counts_as_its_real_file(tmp_path: Path) -> None:
    real = touch(tmp_path / "lib" / "a.safetensors")
    (tmp_path / "lib" / "link.safetensors").symlink_to(real)
    (tmp_path / "lib" / "broken.safetensors").symlink_to(tmp_path / "nowhere.safetensors")

    assert find_lora_files([tmp_path / "lib"]).files == (real,)


def test_a_missing_folder_is_reported(tmp_path: Path) -> None:
    found = find_lora_files([tmp_path / "gone"])
    assert found.files == () and found.missing_folders == (tmp_path / "gone",)


def test_an_unreadable_folder_is_reported(tmp_path: Path) -> None:
    locked = tmp_path / "lib" / "locked"
    touch(locked / "a.safetensors")
    locked.chmod(0)
    try:
        found = find_lora_files([tmp_path / "lib"])
    finally:
        locked.chmod(0o755)
    assert found.unreadable_folders == (locked,)


def test_overlapping_folders_give_each_file_once(tmp_path: Path) -> None:
    a = touch(tmp_path / "lib" / "sub" / "a.safetensors")
    assert find_lora_files([tmp_path / "lib", tmp_path / "lib" / "sub"]).files == (a,)


def test_a_file_reached_only_through_links_keeps_the_same_path_whatever_the_order(
    tmp_path: Path,
) -> None:
    touch(tmp_path / "elsewhere" / "z.safetensors")
    first, second = tmp_path / "a", tmp_path / "b"
    for top in (first, second):
        top.mkdir()
        (top / "link").symlink_to(tmp_path / "elsewhere")

    one_way = find_lora_files([second, first]).files
    other_way = find_lora_files([first, second]).files

    assert one_way == other_way == (first / "link" / "z.safetensors",)
