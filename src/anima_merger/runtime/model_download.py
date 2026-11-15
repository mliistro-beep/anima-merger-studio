"""Downloads a model of the catalog from Hugging Face, for those who do not have the file.

Only when the user asks: nothing here is ever started by the setup or by a preview. The address
of each model is fixed, and so is the file that must arrive: its size is known before a byte is
read, and its SHA-256 is checked before the file gets its name. The download is written to
`<name>.partial` in the models folder and goes on from where it stopped at the next run.

Standard library only (`urllib`), and only http(s): the opener has no handler for local files
or FTP, and every redirect must stay on Hugging Face over https.
"""

import contextlib
import errno
import http.client
import os
import re
import shutil
import ssl
import stat
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from email.message import Message
from pathlib import Path
from typing import IO, Final

from anima_merger import __version__
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.io import short_text
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.messages import message
from anima_merger.runtime.model_catalog import TEXT_ENCODER, VAE, CatalogModel
from anima_merger.runtime.model_check import FileFacts, model_link
from anima_merger.runtime.settings import LinkedModel

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl: the lock is not taken there
    fcntl = None  # type: ignore[assignment]

PARTIAL_SUFFIX: Final = ".partial"
CHUNK_BYTES = 1024 * 1024
TIMEOUT_SECONDS: Final = 30.0  # for the connection and for each read, not for the whole file
FREE_MARGIN: Final = 64 * 1024 * 1024  # left free on the disk besides the file
_FILE_MODE = 0o644
_USER_AGENT = f"anima-merger-studio/{__version__}"
_REPOSITORY = "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files"
_SOURCES: Final = {
    TEXT_ENCODER.key: f"{_REPOSITORY}/text_encoders/{TEXT_ENCODER.filename}",
    VAE.key: f"{_REPOSITORY}/vae/{VAE.filename}",
}
_HUGGING_FACE_DOMAINS: Final = ("huggingface.co", "hf.co")
_HTTPS_PORT = 443
_HOST_NAME = re.compile(r"[a-z0-9.-]+")
_LOCK_HELD = (errno.EAGAIN, errno.EACCES)  # what flock says when another process holds the lock
_RETRY = "Check the connection and run the command again: it goes on from where it stopped"
_DISK = (
    "Check the free space and the disk, then run the command again: it goes on from where it "
    "stopped"
)
_CERTIFICATE = (
    "Check the date and the time of the computer and its certificates (a proxy or an antivirus "
    "may replace them): the app downloads only over a verified connection"
)
_NOT_THE_FILE = (
    "Nothing was kept. Try again later; if it happens again, get the file from another place "
    "and link it with 'anima-merger models link'"
)

UrlRule = Callable[[str], bool]


class ModelDownloadError(AnimaMergerError):
    """The model could not be downloaded; the message says why and what to do."""


def source_url(model: CatalogModel) -> str:
    """The address `model` is downloaded from; ModelDownloadError when it has none."""
    url = _SOURCES.get(model.key)
    if url is None or not url.endswith("/" + model.filename):
        raise ModelDownloadError(
            f"{short_text(model.key)}: this model cannot be downloaded by the app. Link a copy "
            "you have with 'anima-merger models link'"
        )
    return url


def is_hugging_face_url(url: str) -> bool:
    """True for an https address of Hugging Face or of its file servers (default port, no user
    name in it)."""
    if any(char.isspace() or not char.isprintable() for char in url):
        return False  # urlsplit drops some of these silently
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    if not _HOST_NAME.fullmatch(host):  # an escaped or non-ASCII host is read differently later
        return False
    on_site = any(host == name or host.endswith("." + name) for name in _HUGGING_FACE_DOMAINS)
    plain = parts.username is None and parts.password is None and port in (None, _HTTPS_PORT)
    return parts.scheme == "https" and on_site and plain


def free_bytes_of(folder: Path) -> int:
    """The free space of the disk that holds the existing `folder`."""
    return shutil.disk_usage(folder).free


def _site(url: str) -> str:
    """Scheme and host of `url` only: the rest may hold a token, and is of no use to the user."""
    try:
        parts = urllib.parse.urlsplit(url)
        return short_text(f"{parts.scheme}://{parts.hostname or ''}")
    except ValueError:
        return "an address that cannot be read"


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to an address the rule allows."""

    def __init__(self, allowed: UrlRule, dest: Path) -> None:
        self._allowed = allowed
        self._dest = dest

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not self._allowed(newurl):
            problem = f"the server sent the app to another site ({_site(newurl)}), so it stopped"
            raise ModelDownloadError(message(self._dest, problem, _NOT_THE_FILE))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener(allowed: UrlRule, dest: Path) -> urllib.request.OpenerDirector:
    """An opener for http(s) only: no handler for local files, FTP or data addresses."""
    opener = urllib.request.OpenerDirector()
    handlers: tuple[urllib.request.BaseHandler, ...] = (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        urllib.request.HTTPDefaultErrorHandler(),
        _CheckedRedirects(allowed, dest),
        urllib.request.HTTPErrorProcessor(),
    )
    for handler in handlers:
        opener.add_handler(handler)
    return opener


@contextlib.contextmanager
def _partial_file(path: Path) -> Iterator[IO[bytes]]:
    """The partial file, open for appending and locked: a link is not followed, and a second
    download of the same model does not write into it."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)  # a FIFO with this name fails at once, it never waits
    try:
        descriptor = os.open(path, flags, _FILE_MODE)
    except OSError as exc:
        problem = f"the file for the download could not be opened ({type(exc).__name__})"
        advice = "Check that the models folder exists and is writable, and that this name is free"
        raise ModelDownloadError(message(path, problem, advice)) from exc
    with os.fdopen(descriptor, "ab", buffering=0) as handle:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):  # pragma: no cover - a device, a FIFO
            problem = "the file for the download could not be opened (it is not a regular file)"
            raise ModelDownloadError(message(path, problem, "Remove it and run the command again"))
        if fcntl is not None:  # pragma: no branch - None only on Windows
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in _LOCK_HELD:
                    problem = "another download of this model is running"
                    advice = "Wait for it to finish"
                    raise ModelDownloadError(message(path, problem, advice)) from exc
                # a file system without locks (some network ones): go on without it
        yield handle


def _is_the_rest(
    model: CatalogModel, dest: Path, status: int, headers: Message, offset: int
) -> bool:
    """True when the answer is the rest of the file from `offset`, False when it is the whole
    file from the start; ModelDownloadError when it is neither."""
    encoding = headers.get("Content-Encoding", "identity").strip().lower()
    if encoding not in ("", "identity"):
        problem = f"the server sent the file encoded ({short_text(encoding)}), which was not asked"
        raise ModelDownloadError(message(dest, problem, _RETRY))
    if status == http.client.PARTIAL_CONTENT:
        expected = f"bytes {offset}-{model.size - 1}/{model.size}"
        if headers.get("Content-Range", "").strip() != expected:
            problem = "the server sent another part of the file than the one asked for"
            raise ModelDownloadError(message(dest, problem, _RETRY))
        return True
    if status != http.client.OK:
        problem = f"the server answered HTTP {status} instead of the file"
        raise ModelDownloadError(message(dest, problem, _RETRY))
    return False


def _disk_error(dest: Path, exc: OSError) -> ModelDownloadError:
    reason = short_text(exc.strerror or type(exc).__name__)
    problem = f"the download could not be written to the disk ({reason})"
    return ModelDownloadError(message(dest, problem, _DISK))


def _empty(handle: IO[bytes], dest: Path) -> None:
    try:
        handle.truncate(0)
    except OSError as exc:
        raise _disk_error(dest, exc) from exc


def _write(handle: IO[bytes], chunk: bytes, dest: Path) -> None:
    try:
        handle.write(chunk)
    except OSError as exc:
        raise _disk_error(dest, exc) from exc


def _receive(
    model: CatalogModel,
    dest: Path,
    response: http.client.HTTPResponse,
    handle: IO[bytes],
    offset: int,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> None:
    """Append the body of `response` to the partial file, never more than the model has: a
    longer body is not read to its end, and the SHA-256 says later whether these bytes are the
    model."""
    if not _is_the_rest(model, dest, response.status, response.headers, offset):
        _empty(handle, dest)  # the whole file is coming: what was there is of no use
        offset = 0
        announced = response.headers.get("Content-Length")
        if announced is not None and announced.strip() != str(model.size):
            problem = (
                f"the server announces {short_text(announced.strip())} bytes, the model has "
                f"{model.size} bytes: the published file is not the one the app expects"
            )
            raise ModelDownloadError(message(dest, problem, _NOT_THE_FILE))
    done = offset
    while done < model.size:
        if cancel is not None and cancel():
            raise Cancelled
        # read1: what has arrived, without waiting for a full chunk, so that cancel is quick
        chunk = response.read1(min(CHUNK_BYTES, model.size - done))
        if not chunk:
            problem = f"the connection ended after {done} of {model.size} bytes"
            raise ModelDownloadError(message(dest, problem, _RETRY))
        _write(handle, chunk, dest)
        done += len(chunk)
        if progress is not None:
            progress(done, model.size)


def network_error(dest: Path, url: str, exc: Exception) -> ModelDownloadError:
    """The error to show for a failed connection or a broken answer, with its cause."""
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, ssl.SSLCertVerificationError):
        problem = f"the identity of {_site(url)} could not be verified (its certificate)"
        return ModelDownloadError(message(dest, problem, _CERTIFICATE))
    name = type(reason).__name__ if isinstance(reason, BaseException) else type(exc).__name__
    problem = f"the download from {_site(url)} failed ({name}: {short_text(str(reason))})"
    return ModelDownloadError(message(dest, problem, _RETRY))


def _fetch(
    model: CatalogModel,
    url: str,
    dest: Path,
    handle: IO[bytes],
    offset: int,
    *,
    allowed: UrlRule,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
    timeout: float,
) -> None:
    headers = {"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"}
    request = urllib.request.Request(url, headers=headers)  # noqa: S310
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        with _opener(allowed, dest).open(request, timeout=timeout) as response:
            _receive(model, dest, response, handle, offset, progress, cancel)
    except ModelDownloadError:  # ours (a ValueError like every error of the app): as it is
        raise
    except urllib.error.HTTPError as exc:
        exc.close()
        problem = f"the server answered HTTP {exc.code} instead of the file"
        raise ModelDownloadError(message(dest, problem, _RETRY)) from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise network_error(dest, url, exc) from exc


def _already_there(dest: Path) -> ModelDownloadError:
    problem = "there is already a file with this name, and the app never replaces a file"
    advice = (
        "If it is the model, link it with 'anima-merger models link'; if not, move it away "
        "and run the command again"
    )
    return ModelDownloadError(message(dest, problem, advice))


def _is_the_open_file(path: Path, opened: os.stat_result) -> bool:
    """True while `path` still names the regular file that was opened (not a link to it)."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    same = (info.st_ino, info.st_dev) == (opened.st_ino, opened.st_dev)
    return same and stat.S_ISREG(info.st_mode)


def _give_name(partial: Path, dest: Path) -> None:
    """Give the partial file its final name without ever replacing a file: a hard link fails
    when the name is taken, which a rename would not do on every system."""
    try:
        os.link(partial, dest)
    except FileExistsError:
        raise _already_there(dest) from None
    except OSError:  # a file system without hard links
        if os.path.lexists(dest):
            raise _already_there(dest) from None
        os.rename(partial, dest)


def _named(
    model: CatalogModel,
    partial: Path,
    dest: Path,
    handle: IO[bytes],
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> LinkedModel:
    """Check the content of the complete partial file, give it its name and return its link.

    Called with the partial file still open and locked: the file that is checked and named is
    the one that was written, not one put at that path meanwhile.
    """
    opened = os.fstat(handle.fileno())
    before = FileFacts(opened.st_size, opened.st_mtime_ns)
    if before.size != model.size or not _is_the_open_file(partial, opened):
        raise FileChanged(partial)
    link = model_link(model, dest, before)
    digest = sha256_of_file(partial, expected_size=model.size, progress=progress, cancel=cancel)
    if digest != model.sha256:
        with contextlib.suppress(OSError):
            partial.unlink()
        problem = (
            "the file that arrived is not the one the app expects: the size is right but the "
            "content is not (SHA-256)"
        )
        raise ModelDownloadError(message(dest, problem, _NOT_THE_FILE))
    if not _is_the_open_file(partial, opened):
        raise FileChanged(partial)
    _give_name(partial, dest)
    after = os.fstat(handle.fileno())
    if not _is_the_open_file(dest, opened) or FileFacts(after.st_size, after.st_mtime_ns) != before:
        raise FileChanged(dest)
    with contextlib.suppress(OSError):  # gone already after a rename; still open on Windows
        partial.unlink()
    return link


def download_model(
    model: CatalogModel,
    url: str,
    folder: Path,
    *,
    allowed: UrlRule = is_hugging_face_url,
    progress: ProgressFn | None = None,
    check_progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    timeout: float = TIMEOUT_SECONDS,
    free_bytes: Callable[[Path], int] = free_bytes_of,
) -> LinkedModel:
    """Download `model` from `url` into the existing `folder` and return the link to save.

    The bytes go to `<filename>.partial`, which a later call continues; the file gets its name
    only when its size and its SHA-256 are those of the catalog, and a file that is already
    there is never replaced. `allowed` says which addresses may be asked, redirects included.
    `progress` counts the bytes of the file, `check_progress` those of the final check.

    ModelDownloadError when the file could not be had (what arrived is kept, unless it is not
    the model); `Cancelled` when `cancel()` says so (what arrived is kept).
    """
    folder = Path(os.path.abspath(folder))
    dest = folder / model.filename
    partial = folder / (model.filename + PARTIAL_SUFFIX)
    if not allowed(url):
        problem = f"{_site(url)} is not an address of Hugging Face over https"
        raise ModelDownloadError(message(dest, problem, "Link a copy of the file you have"))
    if os.path.lexists(dest):
        raise _already_there(dest)
    with _partial_file(partial) as handle:
        offset = os.fstat(handle.fileno()).st_size
        if offset > model.size:
            _empty(handle, dest)
            offset = 0
        if offset < model.size:
            missing = model.size - offset
            free = free_bytes(folder)
            if free < missing + FREE_MARGIN:
                problem = (
                    f"not enough free space: {missing // 1_000_000} MB are still to download "
                    f"and the disk has {free // 1_000_000} MB free"
                )
                raise ModelDownloadError(message(folder, problem, "Free some space and retry"))
            _fetch(
                model,
                url,
                dest,
                handle,
                offset,
                allowed=allowed,
                progress=progress,
                cancel=cancel,
                timeout=timeout,
            )
            try:
                os.fsync(handle.fileno())
            except OSError as exc:
                raise _disk_error(dest, exc) from exc
        link = _named(model, partial, dest, handle, check_progress, cancel)
    if os.name == "nt":  # pragma: no cover - Windows cannot remove a file that is open
        with contextlib.suppress(OSError):
            partial.unlink()
    return link
