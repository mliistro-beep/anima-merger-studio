"""Makes the data folder ready and checks who may write in it. Standard library only.

The app creates a venv in the data folder and runs the Python inside it. In a folder that another
user of the machine can write, that user could put a program of their own in place of
`venv/bin/python`. So, before anything is installed or run:

- a data folder the app creates is private to the user (mode 0o700);
- a data folder that belongs to another user is refused;
- a data folder that others may write is refused on a file system that keeps permissions (ext4,
  btrfs, xfs...), where it is nearly always a mistake to fix with chmod. On disks formatted NTFS
  or exFAT and on network shares every folder looks writable by all whatever the user does, so
  there (and where the file system cannot be told) it is used, with a warning. Write access of
  the user's own group does not count: where each user has a private group (the default on
  Debian and Ubuntu) every new folder has it;
- `venv`, `venv/bin`, `sd-scripts`, `markers` and `logs` must not be links, must belong to the
  user and (where permissions are kept) must not be writable by others: what runs, and what the
  app writes while it runs, must be inside the folder that was checked. `models` and
  `generated` may be links, to keep the big files on another disk.

`check_data_dir_access` only looks, and is run every time the app is about to use the venv (the
launcher at each start, `setup`): a folder that was fine when the runtime was installed may have
been changed since. `prepare_data_dir` also creates what is missing, before an installation.
"""

import os
import re
import stat
from pathlib import Path

from anima_merger.core.messages import message_t
from anima_merger.i18n import N_
from anima_merger.runtime.data_dir import DATA_DIR_ENV, DataDirError, check_data_dir
from anima_merger.runtime.paths import RuntimePaths, create_folders

try:
    import grp
    import pwd
except ImportError:  # pragma: no cover - Windows has neither
    grp = None  # type: ignore[assignment]
    pwd = None  # type: ignore[assignment]

_PRIVATE_MODE = 0o700
_CHOOSE_ANOTHER = N_(
    "Choose another data folder in the settings file or with the variable {variable}"
)


# File systems that do not keep POSIX permissions, as /proc/mounts names them: what the folder
# shows there is decided by the mount options, not by the user.
# Network shares and remote FUSE mounts are not here: there another party really can write.
_NO_PERMISSIONS = frozenset(
    {"ntfs", "ntfs3", "ntfs-3g", "fuseblk", "exfat", "fuse.exfat", "vfat", "msdos", "9p", "drvfs"}
)
_OCTAL_ESCAPE = re.compile(r"\\([0-7]{3})")
_MOUNTS = Path("/proc/mounts")
_MOUNT_FIELDS = 3


def _unescape_mount(text: str) -> str:
    """A mount point as /proc/mounts writes it: a space is `\\040`, and so on in octal (only
    space, tab, newline and backslash are written so; every other character is as it is)."""
    return _OCTAL_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), text)


def _filesystem_type(folder: Path) -> str | None:
    """The type of the file system `folder` is on, or None when it cannot be told (not Linux)."""
    try:
        target = folder.resolve()
        rows = _MOUNTS.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    best: tuple[int, str] | None = None
    for row in rows:
        fields = row.split()
        if len(fields) < _MOUNT_FIELDS:
            continue
        mount = Path(_unescape_mount(fields[1]))
        if target != mount and mount not in target.parents:
            continue
        depth = len(mount.parts)
        if best is None or depth >= best[0]:  # later rows cover earlier ones at the same place
            best = (depth, fields[2])
    return None if best is None else best[1]


def _current_user() -> int | None:
    """The numeric id of the user, or None where the system has none (Windows)."""
    geteuid = getattr(os, "geteuid", None)
    return geteuid() if callable(geteuid) else None


def _current_group() -> int | None:
    getegid = getattr(os, "getegid", None)
    return getegid() if callable(getegid) else None


def _group_is_private(group: int) -> bool:
    """True when the group has no member but its one user (the private group Debian and Ubuntu
    give each user); False when it cannot be told. Only asked where users have numeric ids,
    so never on Windows, where `grp` and `pwd` do not exist."""
    try:
        members = set(grp.getgrgid(group).gr_mem)
        members |= {user.pw_name for user in pwd.getpwall() if user.pw_gid == group}
    except (KeyError, OSError):
        return False
    return len(members) <= 1


def _others_may_write(info: os.stat_result) -> bool:
    """True when someone who is not the user may write: everybody, or a group that is not the
    user's own private group (a new folder is group-writable there, and nobody else is in it)."""
    if info.st_mode & stat.S_IWOTH:
        return True
    if not info.st_mode & stat.S_IWGRP:
        return False
    return info.st_gid != _current_group() or not _group_is_private(info.st_gid)


def check_data_dir_access(paths: RuntimePaths) -> tuple[str, ...]:
    """Look at who owns and who may write the data folder and its parts that hold programs;
    return the warnings to show. Nothing is created; a folder that is not there yet is fine.
    DataDirError when the folder must not be used."""
    root = paths.root
    try:
        info = root.stat()
    except FileNotFoundError:
        return ()
    except OSError as exc:
        problem = N_("the data folder could not be checked ({reason})")
        raise DataDirError(
            message_t(
                root, problem, _CHOOSE_ANOTHER, reason=type(exc).__name__, variable=DATA_DIR_ENV
            )
        ) from exc
    kind = _filesystem_type(root)
    keeps_permissions = kind is not None and kind not in _NO_PERMISSIONS
    warnings = _owner_warnings(root, info, keeps_permissions=keeps_permissions)
    _check_own_folders(paths, keeps_permissions=keeps_permissions)
    return warnings


def check_config_dir_access(folder: Path) -> tuple[str, ...]:
    """Warnings (not errors) when other users may write in the folder of the settings file: they
    could change the data folder the app uses. Nothing is created or changed; a folder that is
    not there, cannot be looked at, or is on a disk that keeps no permissions has none."""
    if _current_user() is None:
        return ()
    try:
        info = folder.stat()
    except OSError:
        return ()
    if _filesystem_type(folder) in _NO_PERMISSIONS or not _others_may_write(info):
        return ()
    problem = N_(
        "other users of this computer may write in the folder of the settings file, and could "
        "change the folders the app uses"
    )
    return (message_t(folder, problem, N_("Make it writable only by you (chmod go-w)")),)


def prepare_data_dir(paths: RuntimePaths) -> tuple[str, ...]:
    """Create the data folder and the folders the app writes into, after checking who may
    write there; return the warnings to show the user. DataDirError when it must not be used."""
    root = check_data_dir(paths.root)
    try:
        root.mkdir(mode=_PRIVATE_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        problem = N_("the data folder could not be created ({reason})")
        raise DataDirError(
            message_t(
                root, problem, _CHOOSE_ANOTHER, reason=type(exc).__name__, variable=DATA_DIR_ENV
            )
        ) from exc
    warnings = check_data_dir_access(paths)
    create_folders(paths)
    return warnings


_OTHERS_WRITE = N_(
    "other users of this computer may write here, and could change what the app runs"
)


def _owner_warnings(
    root: Path, info: os.stat_result, *, keeps_permissions: bool
) -> tuple[str, ...]:
    user = _current_user()
    if user is None:
        return ()
    if info.st_uid != user:
        problem = N_("the data folder belongs to another user, who could change what the app runs")
        raise DataDirError(message_t(root, problem, _CHOOSE_ANOTHER, variable=DATA_DIR_ENV))
    if not _others_may_write(info):
        return ()
    if keeps_permissions:
        advice = N_("Make it writable only by you (chmod go-w), or choose another data folder")
        raise DataDirError(message_t(root, _OTHERS_WRITE, advice))
    return (
        message_t(
            root,
            _OTHERS_WRITE,
            N_(
                "If you share this computer, choose a folder only you can write; on a disk "
                "formatted NTFS or exFAT every folder looks like this and it can be ignored"
            ),
        ),
    )


def _check_own_folders(paths: RuntimePaths, *, keeps_permissions: bool) -> None:
    """Refuse a link, another user's folder or (where permissions are kept) a folder others may
    write, where the app runs programs or writes its logs."""
    user = _current_user()
    folders = (
        paths.venv_dir,
        paths.venv_python.parent,
        paths.sd_scripts_dir,
        paths.markers_dir,
        paths.logs_dir,
    )
    for folder in folders:
        try:
            info = folder.lstat()
        except OSError:
            continue  # not there yet: the app makes it
        remake = N_("Remove it (the setup makes it again), or choose another data folder")
        if stat.S_ISLNK(info.st_mode):
            raise DataDirError(
                message_t(
                    folder,
                    N_(
                        "this part of the data folder is a link, and what the app runs must be "
                        "inside the data folder itself"
                    ),
                    N_(
                        "Remove the link (the setup makes the folder again), or move the whole "
                        "data folder instead"
                    ),
                )
            )
        if user is None:
            continue
        if info.st_uid != user:
            problem = N_(
                "this part of the data folder belongs to another user, who could change "
                "what the app runs"
            )
            raise DataDirError(message_t(folder, problem, remake))
        if keeps_permissions and _others_may_write(info):
            advice = N_("Make it writable only by you (chmod -R go-w), or remove it")
            raise DataDirError(message_t(folder, _OTHERS_WRITE, advice))
