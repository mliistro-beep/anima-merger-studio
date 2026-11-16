"""Who may write in the data folder: checked before a venv is created or run inside it."""

import os
import stat
from pathlib import Path

import pytest

from anima_merger.runtime import data_dir_access
from anima_merger.runtime.data_dir import DataDirError
from anima_merger.runtime.data_dir_access import check_data_dir_access, prepare_data_dir
from anima_merger.runtime.paths import RuntimePaths


def mode_of(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_new_data_folder_is_private_to_the_user(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path / "new" / "data")

    warnings = prepare_data_dir(paths)

    assert warnings == ()
    assert paths.root.is_dir()
    assert mode_of(paths.root) == 0o700
    made = sorted(p.name for p in paths.root.iterdir())
    assert made == ["generated", "logs", "markers", "models", "work"]
    # A second time the folders are there, and the user's own are accepted.
    assert prepare_data_dir(paths) == ()


def test_an_existing_folder_keeps_its_mode_and_content(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path)
    tmp_path.chmod(0o755)
    (tmp_path / "mine.txt").write_text("x")

    assert prepare_data_dir(paths) == ()

    assert mode_of(tmp_path) == 0o755
    assert (tmp_path / "mine.txt").read_text() == "x"


def test_write_access_of_the_own_group_is_not_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Debian and Ubuntu give each user a private group and new folders are group-writable.
    monkeypatch.setattr(data_dir_access, "_group_is_private", lambda group: True)
    tmp_path.chmod(0o775)
    assert prepare_data_dir(RuntimePaths(tmp_path)) == ()
    tmp_path.chmod(0o700)


def test_write_access_of_an_own_group_shared_with_others_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A primary group such as `users`, shared by every account of the machine.
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "ext4")
    monkeypatch.setattr(data_dir_access, "_group_is_private", lambda group: False)
    tmp_path.chmod(0o775)
    try:
        with pytest.raises(DataDirError, match="other users of this computer may write"):
            prepare_data_dir(RuntimePaths(tmp_path))
    finally:
        tmp_path.chmod(0o700)


def test_a_group_is_private_when_it_has_one_member_at_most(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Group:
        def __init__(self, members: list[str]) -> None:
            self.gr_mem = members

    class User:
        def __init__(self, name: str, group: int) -> None:
            self.pw_name = name
            self.pw_gid = group

    users = [User("me", 1000), User("other", 100), User("third", 100)]
    groups = {1000: Group([]), 100: Group([]), 50: Group(["me", "other"]), 60: Group(["me"])}
    monkeypatch.setattr("pwd.getpwall", lambda: users)
    monkeypatch.setattr("grp.getgrgid", lambda group: groups[group])

    assert data_dir_access._group_is_private(1000)  # only the primary group of `me`
    assert data_dir_access._group_is_private(60)
    assert not data_dir_access._group_is_private(100)  # the primary group of two users
    assert not data_dir_access._group_is_private(50)  # two listed members
    assert not data_dir_access._group_is_private(999)  # unknown: cannot be told


def test_the_check_alone_creates_nothing_and_accepts_a_missing_folder(tmp_path: Path) -> None:
    missing = RuntimePaths(tmp_path / "missing")
    assert check_data_dir_access(missing) == ()
    assert not missing.root.exists()
    assert check_data_dir_access(RuntimePaths(tmp_path)) == ()
    assert list(tmp_path.iterdir()) == []


def test_a_folder_that_cannot_be_looked_at_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path) -> os.stat_result:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "stat", refuse)
    with pytest.raises(DataDirError, match="could not be checked"):
        check_data_dir_access(RuntimePaths(tmp_path))


@pytest.mark.parametrize("part", ["venv", "venv/bin", "sd-scripts", "markers", "logs"])
def test_a_code_folder_others_may_write_is_refused_where_permissions_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    # The folder was fine when the runtime was installed and was opened up later.
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "ext4")
    folder = tmp_path / part
    folder.mkdir(parents=True)
    folder.chmod(0o777)
    try:
        with pytest.raises(DataDirError) as caught:
            check_data_dir_access(RuntimePaths(tmp_path, platform="linux"))
    finally:
        folder.chmod(0o700)
    assert repr(str(folder)) in str(caught.value)
    assert "other users of this computer may write" in str(caught.value)


def test_a_code_folder_others_may_write_is_accepted_on_a_disk_without_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "exfat")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv").chmod(0o777)
    tmp_path.chmod(0o777)
    try:
        assert len(check_data_dir_access(RuntimePaths(tmp_path))) == 1  # the warning of the root
    finally:
        tmp_path.chmod(0o700)
        (tmp_path / "venv").chmod(0o700)


def test_write_access_of_another_group_is_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: "exfat")
    monkeypatch.setattr(data_dir_access, "_current_group", lambda: os.getegid() + 1)
    tmp_path.chmod(0o775)
    assert len(prepare_data_dir(RuntimePaths(tmp_path))) == 1
    tmp_path.chmod(0o700)


@pytest.mark.parametrize("kind", ["ext4", "btrfs", "xfs", "tmpfs"])
def test_a_folder_others_can_write_is_refused_where_permissions_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: kind)
    tmp_path.chmod(0o777)
    try:
        with pytest.raises(DataDirError) as caught:
            prepare_data_dir(RuntimePaths(tmp_path))
    finally:
        tmp_path.chmod(0o700)
    assert "other users of this computer may write" in str(caught.value)
    assert "chmod go-w" in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_the_real_file_system_of_the_test_folder_is_found(tmp_path: Path) -> None:
    kind = data_dir_access._filesystem_type(tmp_path)
    assert kind is not None
    assert kind not in data_dir_access._NO_PERMISSIONS
    assert data_dir_access._filesystem_type(Path("/proc")) == "proc"


def test_the_deepest_mount_point_decides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mounts = tmp_path / "mounts"
    disk = tmp_path / "my disk"
    (disk / "data").mkdir(parents=True)
    escaped = str(disk).replace(" ", "\\040")
    accented = tmp_path / "Dischè 日本"
    (accented / "data").mkdir(parents=True)
    rows = ["/dev/a / ext4 rw 0 0", "broken row", f"/dev/b {escaped} exfat rw 0 0"]
    rows.append("/dev/d " + str(accented).replace(" ", "\\040") + " ntfs3 rw 0 0")
    mounts.write_text("\n".join([*rows, "/dev/c /other xfs rw 0 0", ""]), encoding="utf-8")
    monkeypatch.setattr(data_dir_access, "_MOUNTS", mounts)
    assert data_dir_access._filesystem_type(disk / "data") == "exfat"
    assert data_dir_access._filesystem_type(tmp_path) == "ext4"
    # A name with accents or another script is matched as it is written.
    assert data_dir_access._filesystem_type(accented / "data") == "ntfs3"
    # A folder that is not there yet is on the disk of the folder above it.
    assert data_dir_access._filesystem_type(disk / "not" / "yet") == "exfat"


@pytest.mark.parametrize("kind", ["cifs", "fuse.sshfs", "nfs4"])
def test_a_network_share_is_not_a_disk_without_permissions(kind: str) -> None:
    # There another party really can write: an open folder is refused, not only warned about.
    assert kind not in data_dir_access._NO_PERMISSIONS


def test_without_the_mounts_table_the_file_system_is_not_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_dir_access, "_MOUNTS", tmp_path / "missing")
    assert data_dir_access._filesystem_type(tmp_path) is None
    empty = tmp_path / "empty"
    empty.write_text("")
    monkeypatch.setattr(data_dir_access, "_MOUNTS", empty)
    assert data_dir_access._filesystem_type(tmp_path) is None


@pytest.mark.parametrize("kind", ["exfat", "fuseblk", None])
@pytest.mark.parametrize("mode", [0o757, 0o777])
def test_a_folder_others_can_write_is_used_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int, kind: str | None
) -> None:
    # Disks formatted NTFS or exFAT show every folder as writable by all: refusing would
    # block a legitimate use, so the user is told what it means instead.
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda folder: kind)
    paths = RuntimePaths(tmp_path)
    tmp_path.chmod(mode)

    warnings = prepare_data_dir(paths)

    assert len(warnings) == 1
    assert repr(str(tmp_path)) in warnings[0]
    assert "other users" in warnings[0]
    tmp_path.chmod(0o700)


def test_a_folder_of_another_user_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_dir_access, "_current_user", lambda: os.geteuid() + 1)
    with pytest.raises(DataDirError) as caught:
        prepare_data_dir(RuntimePaths(tmp_path))
    assert "belongs to another user" in str(caught.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["venv", "sd-scripts", "markers", "logs"])
def test_a_link_in_place_of_a_folder_that_holds_code_is_refused(tmp_path: Path, name: str) -> None:
    paths = RuntimePaths(tmp_path / "data")
    paths.root.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (paths.root / name).symlink_to(elsewhere)

    with pytest.raises(DataDirError) as caught:
        prepare_data_dir(paths)

    assert repr(str(paths.root / name)) in str(caught.value)
    assert "is a link" in str(caught.value)


def test_a_code_folder_of_another_user_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = RuntimePaths(tmp_path)
    paths.venv_dir.mkdir()
    real_stat = os.stat_result
    mine = os.geteuid()

    def lstat_as_other(self: Path) -> os.stat_result:
        info = os.lstat(self)
        if self != paths.venv_dir:
            return info
        return real_stat((info.st_mode, 0, 0, 1, mine + 1, info.st_gid, 0, 0, 0, 0))

    monkeypatch.setattr(Path, "lstat", lstat_as_other)

    with pytest.raises(DataDirError) as caught:
        prepare_data_dir(paths)

    assert repr(str(paths.venv_dir)) in str(caught.value)
    assert "belongs to another user" in str(caught.value)


@pytest.mark.parametrize("name", ["models", "generated"])
def test_a_link_for_models_or_images_is_accepted(tmp_path: Path, name: str) -> None:
    # Moving the big folders to another disk with a link is a normal thing to do.
    paths = RuntimePaths(tmp_path / "data")
    paths.root.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (paths.root / name).symlink_to(elsewhere)

    assert prepare_data_dir(paths) == ()


def test_a_data_folder_that_is_a_link_to_a_folder_is_accepted(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    assert prepare_data_dir(RuntimePaths(link)) == ()
    assert (real / "logs").is_dir()


def test_a_file_in_the_way_is_the_error_of_the_check(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(DataDirError, match="not a folder"):
        prepare_data_dir(RuntimePaths(blocker / "data"))


def test_a_folder_that_cannot_be_created_is_a_typed_error(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    try:
        with pytest.raises(DataDirError, match="could not be created"):
            prepare_data_dir(RuntimePaths(locked / "data"))
    finally:
        locked.chmod(0o700)


def test_without_user_ids_the_owner_is_not_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows: no numeric owner and no group or world write bits to read.
    monkeypatch.setattr(data_dir_access, "_current_user", lambda: None)
    tmp_path.chmod(0o777)
    (tmp_path / "venv").mkdir()
    assert prepare_data_dir(RuntimePaths(tmp_path)) == ()
    tmp_path.chmod(0o700)


def test_a_config_folder_only_the_user_writes_has_no_warning(tmp_path: Path) -> None:
    tmp_path.chmod(0o700)

    assert data_dir_access.check_config_dir_access(tmp_path) == ()


def test_a_config_folder_everybody_writes_has_a_warning_with_what_to_do(tmp_path: Path) -> None:
    tmp_path.chmod(0o777)
    try:
        (warning,) = data_dir_access.check_config_dir_access(tmp_path)
    finally:
        tmp_path.chmod(0o700)

    assert repr(str(tmp_path)) in warning
    assert "other users" in warning
    assert "chmod go-w" in warning


def test_a_config_folder_that_is_not_there_yet_has_no_warning(tmp_path: Path) -> None:
    assert data_dir_access.check_config_dir_access(tmp_path / "later") == ()


def test_a_config_folder_that_cannot_be_looked_at_has_no_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path) -> os.stat_result:
        raise PermissionError

    monkeypatch.setattr(Path, "stat", refuse)

    assert data_dir_access.check_config_dir_access(tmp_path) == ()


def test_without_user_ids_the_config_folder_is_not_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_dir_access, "_current_user", lambda: None)
    tmp_path.chmod(0o777)
    try:
        assert data_dir_access.check_config_dir_access(tmp_path) == ()
    finally:
        tmp_path.chmod(0o700)
