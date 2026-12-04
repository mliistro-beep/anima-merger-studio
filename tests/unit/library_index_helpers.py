"""LibraryIndex values built in memory (no file is read), for the Library tests."""

from pathlib import Path

from anima_merger.library.model import Anchor, FileFacts, FileRecord, RunRecord, UserData

SHA_A = "a" * 64
SHA_B = "b" * 64


def facts(
    path: str,
    run: str = "acl",
    *,
    epoch: int | None = None,
    suffix: int | None = None,
    size: int = 100,
    mtime_ns: int = 1,
    **more: object,
) -> FileFacts:
    return FileFacts.model_validate(
        {
            "path": Path(path),
            "size": size,
            "mtime_ns": mtime_ns,
            "run_name": run,
            "epoch": epoch,
            "suffix": suffix,
            **more,
        }
    )


def anchor(name: str = "acl.safetensors", size: int = 100, sha256: str = SHA_A) -> Anchor:
    return Anchor(name=name, size=size, sha256=sha256)


def run_record(
    folder: str,
    name: str = "acl",
    *,
    data: UserData | None = None,
    chosen: str | None = None,
    anchored: Anchor | None = None,
) -> RunRecord:
    return RunRecord(
        folder=Path(folder),
        name=name,
        data=data or UserData(type="character"),
        chosen=chosen,
        anchor=anchored or anchor(),
    )


def file_record(path: str, data: UserData, anchored: Anchor | None = None) -> FileRecord:
    return FileRecord(path=Path(path), data=data, anchor=anchored or anchor(Path(path).name))
