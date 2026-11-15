"""Downloading a model of the catalog: a local HTTP server stands for the network."""

import errno
import hashlib
import http.server
import os
import socket
import ssl
import threading
import urllib.error
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import Cancelled
from anima_merger.runtime import model_download
from anima_merger.runtime.model_catalog import CATALOG, CatalogModel
from anima_merger.runtime.model_download import (
    ModelDownloadError,
    download_model,
    is_hugging_face_url,
    source_url,
)

CONTENT = b"0123456789abcdefghij"
TINY = CatalogModel(
    "tiny", "Tiny model", "tiny.safetensors", len(CONTENT), hashlib.sha256(CONTENT).hexdigest()
)


@dataclass
class Site:
    """What the local server answers, and what it was asked."""

    content: bytes = CONTENT
    mode: str = "normal"
    redirect_to: str = ""
    base: str = ""
    asked: list[tuple[str, str | None]] = field(default_factory=list)
    release: threading.Event = field(default_factory=threading.Event)

    @property
    def url(self) -> str:
        return f"{self.base}/file"

    def allowed(self, url: str) -> bool:
        return url.startswith(self.base + "/")


class _Handler(http.server.BaseHTTPRequestHandler):
    site: Site
    protocol_version = "HTTP/1.1"  # urllib asks to close after each answer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - the base name
        return

    def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
        site = self.site
        wanted = self.headers.get("Range")
        site.asked.append((self.path, wanted))
        content = site.content
        if self.path == "/redirect":
            self._send(302, b"", {"Location": site.redirect_to, "Content-Length": "0"})
        elif site.mode == "missing":
            self._send(404, b"", {"Content-Length": "0"})
        elif site.mode == "empty":
            self._send(204, b"", {})
        elif site.mode == "slow":
            site.release.wait(5.0)  # until the test is over
            self._send(200, content, {"Content-Length": str(len(content))})
        elif site.mode == "gzip":
            headers = {"Content-Length": str(len(content)), "Content-Encoding": "gzip"}
            self._send(200, content, headers)
        elif site.mode == "chunked":
            pieces = [content[:6], content[6:]]
            body = b"".join(b"%x\r\n%b\r\n" % (len(piece), piece) for piece in pieces)
            self._send(200, body + b"0\r\n\r\n", {"Transfer-Encoding": "chunked"})
        elif site.mode == "short":  # promises the whole file, sends half and hangs up
            self._send(200, content[: len(content) // 2], {"Content-Length": str(len(content))})
        elif site.mode == "unsized":  # no length: the body ends when the connection closes
            self._send(200, content, {})
        elif site.mode == "bad_range":
            headers = {"Content-Range": f"bytes 0-3/{len(content)}", "Content-Length": "4"}
            self._send(206, content[:4], headers)
        elif wanted is not None and site.mode != "no_range":
            start = int(wanted.removeprefix("bytes=").removesuffix("-"))
            body = content[start:]
            headers = {
                "Content-Range": f"bytes {start}-{len(content) - 1}/{len(content)}",
                "Content-Length": str(len(body)),
            }
            self._send(206, body, headers)
        else:
            self._send(200, content, {"Content-Length": str(len(content))})


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)
    state = Site()
    handler = type("Handler", (_Handler,), {"site": state})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    state.base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield state
    state.release.set()
    server.shutdown()
    server.server_close()
    thread.join()


def fetch(site: Site, folder: Path, url: str | None = None, **options: object) -> object:
    return download_model(
        TINY,
        site.url if url is None else url,
        folder,
        allowed=site.allowed,
        **options,  # type: ignore[arg-type]
    )


def partial(folder: Path) -> Path:
    return folder / "tiny.safetensors.partial"


# --- where the files come from ---------------------------------------------------------------


def test_every_model_of_the_catalog_has_a_hugging_face_address_ending_with_its_name() -> None:
    for model in CATALOG:
        url = source_url(model)

        assert is_hugging_face_url(url)
        assert url.startswith("https://huggingface.co/circlestone-labs/Anima/resolve/main/")
        assert url.endswith("/" + model.filename)


def test_a_model_without_an_address_cannot_be_downloaded() -> None:
    with pytest.raises(ModelDownloadError, match="cannot be downloaded"):
        source_url(TINY)


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/a/b/resolve/main/x.safetensors",
        "https://us.aws.cdn.hf.co/xet-bridge-us/abc?X-Xet-Cas-Uid=public",
        "https://cdn-lfs.huggingface.co/repos/ab/cd",
        "https://HuggingFace.co/a",
        "https://huggingface.co:443/a",
    ],
)
def test_https_addresses_of_hugging_face_are_accepted(url: str) -> None:
    assert is_hugging_face_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/a",
        "https://evilhuggingface.co/a",
        "https://huggingface.co.evil.com/a",
        "https://huggingface.co@evil.com/a",
        "https://user:pw@huggingface.co/a",
        "https://huggingface.co:8443/a",
        "https://huggingface.co:x/a",
        "https://hf.co.evil/a",
        "file:///etc/passwd",
        "ftp://huggingface.co/a",
        "huggingface.co/a",
        "https:///a",
        "https://[huggingface.co/a",
        "https://evil.com%2f.huggingface.co/a",
        "https://evil.com%00.huggingface.co/a",
        "https://hugging\tface.co/a",
        "https://huggingface.co/a\n",
        " https://huggingface.co/a",
        "https://xn--hggingface-8db.co/a",
        "https://h\u00fcggingface.co/a",
        "https://huggingface.co\uff0eevil.com/a",
        "",
    ],
)
def test_other_addresses_are_refused(url: str) -> None:
    assert not is_hugging_face_url(url)


# --- a download from start to end ------------------------------------------------------------


def test_the_file_is_downloaded_checked_and_given_its_name(site: Site, tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []
    checked: list[tuple[int, int]] = []

    link = download_model(
        TINY,
        site.url,
        tmp_path,
        allowed=site.allowed,
        progress=lambda done, total: seen.append((done, total)),
        check_progress=lambda done, total: checked.append((done, total)),
    )

    dest = tmp_path / "tiny.safetensors"
    assert dest.read_bytes() == CONTENT
    assert not partial(tmp_path).exists()
    assert (link.key, link.path, link.size, link.sha256) == (
        "tiny",
        dest,
        len(CONTENT),
        TINY.sha256,
    )
    assert link.mtime_ns == dest.stat().st_mtime_ns
    assert seen[-1] == (len(CONTENT), len(CONTENT))
    assert checked[-1] == (len(CONTENT), len(CONTENT))
    assert site.asked == [("/file", None)]


def test_the_file_is_read_in_pieces(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_download, "CHUNK_BYTES", 8)
    seen: list[int] = []

    fetch(site, tmp_path, progress=lambda done, _total: seen.append(done))

    assert seen == [8, 16, 20]
    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT


def test_an_address_that_is_not_allowed_is_never_asked(site: Site, tmp_path: Path) -> None:
    with pytest.raises(ModelDownloadError, match="not an address of Hugging Face"):
        download_model(TINY, site.url, tmp_path)  # the default rule: Hugging Face over https

    assert site.asked == []
    assert list(tmp_path.iterdir()) == []


def test_a_file_already_there_is_never_replaced(site: Site, tmp_path: Path) -> None:
    dest = tmp_path / "tiny.safetensors"
    dest.write_bytes(b"mine")

    with pytest.raises(ModelDownloadError, match="already a file with this name"):
        fetch(site, tmp_path)

    assert dest.read_bytes() == b"mine"
    assert site.asked == []


def test_a_folder_that_does_not_exist_is_an_error(site: Site, tmp_path: Path) -> None:
    with pytest.raises(ModelDownloadError, match="could not be opened"):
        fetch(site, tmp_path / "none")

    assert site.asked == []


def test_too_little_free_space_stops_before_asking(site: Site, tmp_path: Path) -> None:
    with pytest.raises(ModelDownloadError, match="not enough free space"):
        fetch(site, tmp_path, free_bytes=lambda _folder: len(CONTENT) - 1)

    assert site.asked == []


def test_the_free_space_of_the_folder_is_read_from_the_disk(tmp_path: Path) -> None:
    assert model_download.free_bytes_of(tmp_path) > 0


# --- going on from where it stopped ----------------------------------------------------------


def test_a_download_that_stopped_goes_on_from_where_it_was(site: Site, tmp_path: Path) -> None:
    partial(tmp_path).write_bytes(CONTENT[:7])
    seen: list[int] = []

    fetch(site, tmp_path, progress=lambda done, _total: seen.append(done))

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT
    assert site.asked == [("/file", "bytes=7-")]
    assert seen == [len(CONTENT)]


def test_only_the_missing_part_must_fit_on_the_disk(site: Site, tmp_path: Path) -> None:
    partial(tmp_path).write_bytes(CONTENT[:7])

    fetch(site, tmp_path, free_bytes=lambda _folder: len(CONTENT) - 7 + model_download.FREE_MARGIN)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT


def test_a_server_that_sends_the_whole_file_again_is_followed(site: Site, tmp_path: Path) -> None:
    site.mode = "no_range"
    partial(tmp_path).write_bytes(b"old junk")

    fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT


def test_a_complete_partial_file_is_only_checked(site: Site, tmp_path: Path) -> None:
    partial(tmp_path).write_bytes(CONTENT)

    fetch(site, tmp_path, free_bytes=lambda _folder: 0)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT
    assert site.asked == []


def test_a_partial_file_that_is_too_long_is_started_again(site: Site, tmp_path: Path) -> None:
    partial(tmp_path).write_bytes(CONTENT + b"more")

    fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT
    assert site.asked == [("/file", None)]


def test_a_connection_that_ends_early_keeps_what_arrived_for_the_next_run(
    site: Site, tmp_path: Path
) -> None:
    site.mode = "short"

    with pytest.raises(ModelDownloadError, match="it goes on from where it stopped"):
        fetch(site, tmp_path)

    assert partial(tmp_path).read_bytes() == CONTENT[:10]
    assert not (tmp_path / "tiny.safetensors").exists()

    site.mode = "normal"
    fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT
    assert site.asked[-1] == ("/file", "bytes=10-")


def test_cancelling_keeps_what_arrived(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_download, "CHUNK_BYTES", 8)
    asked: list[int] = []

    def cancel() -> bool:
        asked.append(1)
        return len(asked) > 1

    with pytest.raises(Cancelled):
        fetch(site, tmp_path, cancel=cancel)

    assert partial(tmp_path).read_bytes() == CONTENT[:8]
    assert not (tmp_path / "tiny.safetensors").exists()


def test_cancelling_during_the_check_keeps_the_partial_file(site: Site, tmp_path: Path) -> None:
    partial(tmp_path).write_bytes(CONTENT)

    with pytest.raises(Cancelled):
        fetch(site, tmp_path, cancel=lambda: True)

    assert partial(tmp_path).read_bytes() == CONTENT


# --- a server that does not send the expected file -------------------------------------------


def test_a_file_with_another_content_is_refused_and_removed(site: Site, tmp_path: Path) -> None:
    site.content = b"X" * len(CONTENT)

    with pytest.raises(ModelDownloadError, match="not the one the app expects"):
        fetch(site, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_a_file_announced_with_another_size_is_refused_before_reading(
    site: Site, tmp_path: Path
) -> None:
    site.content = CONTENT + b"!"

    with pytest.raises(ModelDownloadError, match="announces '21' bytes"):
        fetch(site, tmp_path)

    assert not (tmp_path / "tiny.safetensors").exists()
    assert partial(tmp_path).read_bytes() == b""


def test_a_file_without_an_announced_size_is_accepted_when_it_is_the_model(
    site: Site, tmp_path: Path
) -> None:
    site.mode = "unsized"

    fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT


def test_a_part_that_is_not_the_one_asked_for_is_refused(site: Site, tmp_path: Path) -> None:
    site.mode = "bad_range"
    partial(tmp_path).write_bytes(CONTENT[:7])

    with pytest.raises(ModelDownloadError, match="another part of the file"):
        fetch(site, tmp_path)

    assert partial(tmp_path).read_bytes() == CONTENT[:7]


def test_a_missing_file_on_the_server_is_an_error_with_its_code(site: Site, tmp_path: Path) -> None:
    site.mode = "missing"

    with pytest.raises(ModelDownloadError, match="HTTP 404"):
        fetch(site, tmp_path)


def test_an_answer_that_is_not_a_file_is_an_error_with_its_code(site: Site, tmp_path: Path) -> None:
    site.mode = "empty"

    with pytest.raises(ModelDownloadError, match="HTTP 204"):
        fetch(site, tmp_path)


def test_an_address_that_cannot_be_read_is_refused(site: Site, tmp_path: Path) -> None:
    with pytest.raises(ModelDownloadError, match="an address that cannot be read"):
        download_model(TINY, "https://[huggingface.co/file", tmp_path)


def test_a_server_that_does_not_answer_in_time_is_an_error(site: Site, tmp_path: Path) -> None:
    site.mode = "slow"

    with pytest.raises(ModelDownloadError, match="it goes on from where it stopped"):
        fetch(site, tmp_path, timeout=0.2)


# --- redirects -------------------------------------------------------------------------------


def test_a_redirect_to_an_allowed_address_is_followed(site: Site, tmp_path: Path) -> None:
    site.redirect_to = site.url
    partial(tmp_path).write_bytes(CONTENT[:7])

    fetch(site, tmp_path, url=f"{site.base}/redirect")

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT
    assert site.asked == [("/redirect", "bytes=7-"), ("/file", "bytes=7-")]


def test_a_redirect_elsewhere_is_refused_and_not_followed(site: Site, tmp_path: Path) -> None:
    port = site.base.rsplit(":", 1)[1]
    site.redirect_to = f"http://localhost:{port}/file?token=secret"

    with pytest.raises(ModelDownloadError, match="sent the app to another site") as caught:
        fetch(site, tmp_path, url=f"{site.base}/redirect")

    assert "localhost" in str(caught.value)
    assert "secret" not in str(caught.value)
    assert site.asked == [("/redirect", None)]
    assert not (tmp_path / "tiny.safetensors").exists()


def test_a_redirect_to_a_local_file_is_refused(site: Site, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_bytes(CONTENT)
    site.redirect_to = secret.as_uri()

    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(ModelDownloadError):
        download_model(TINY, f"{site.base}/redirect", out, allowed=lambda _url: True)

    assert not (out / "tiny.safetensors").exists()
    assert partial(out).read_bytes() == b""


# --- the partial file ------------------------------------------------------------------------


def test_a_partial_file_that_is_a_link_is_not_written_through(site: Site, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.write_bytes(b"keep")
    partial(tmp_path).symlink_to(target)

    with pytest.raises(ModelDownloadError, match="could not be opened"):
        fetch(site, tmp_path)

    assert target.read_bytes() == b"keep"
    assert site.asked == []


def test_a_partial_file_that_is_not_a_file_is_refused(site: Site, tmp_path: Path) -> None:
    partial(tmp_path).mkdir()

    with pytest.raises(ModelDownloadError, match="could not be opened"):
        fetch(site, tmp_path)


def test_two_downloads_of_the_same_model_do_not_run_together(site: Site, tmp_path: Path) -> None:
    fcntl = pytest.importorskip("fcntl")
    descriptor = os.open(partial(tmp_path), os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)

        with pytest.raises(ModelDownloadError, match="another download of this model"):
            fetch(site, tmp_path)
    finally:
        os.close(descriptor)

    assert site.asked == []


def test_a_file_that_appears_while_downloading_is_not_replaced(site: Site, tmp_path: Path) -> None:
    dest = tmp_path / "tiny.safetensors"

    def appear(_done: int, _total: int) -> None:
        dest.write_bytes(b"mine")

    with pytest.raises(ModelDownloadError, match="already a file with this name"):
        fetch(site, tmp_path, check_progress=appear)

    assert dest.read_bytes() == b"mine"
    assert partial(tmp_path).read_bytes() == CONTENT


def test_a_server_that_cannot_be_reached_is_an_error_with_its_cause(
    site: Site, tmp_path: Path
) -> None:
    with socket.socket() as taken:  # a port nobody listens on
        taken.bind(("127.0.0.1", 0))
        port = taken.getsockname()[1]

    with pytest.raises(ModelDownloadError, match="Check the connection") as caught:
        download_model(
            TINY, f"http://127.0.0.1:{port}/file", tmp_path, allowed=lambda _url: True, timeout=2
        )

    assert "ConnectionRefusedError" in str(caught.value)


def test_a_longer_body_is_not_read_past_the_size_of_the_model(site: Site, tmp_path: Path) -> None:
    site.mode = "unsized"
    site.content = CONTENT + b"and much more"

    fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT


def test_a_body_sent_in_chunks_is_put_together(site: Site, tmp_path: Path) -> None:
    site.mode = "chunked"

    fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT


def test_an_encoded_body_is_refused_and_what_was_there_is_kept(site: Site, tmp_path: Path) -> None:
    site.mode = "gzip"
    partial(tmp_path).write_bytes(CONTENT[:7])

    with pytest.raises(ModelDownloadError, match="sent the file encoded"):
        fetch(site, tmp_path)

    assert partial(tmp_path).read_bytes() == CONTENT[:7]


def test_a_whole_file_of_another_size_sent_instead_of_the_rest_is_refused(
    site: Site, tmp_path: Path
) -> None:
    site.mode = "no_range"
    site.content = CONTENT + b"!"
    partial(tmp_path).write_bytes(CONTENT[:7])

    with pytest.raises(ModelDownloadError, match="announces '21' bytes"):
        fetch(site, tmp_path)

    assert partial(tmp_path).read_bytes() == b""


# --- the disk --------------------------------------------------------------------------------


def test_a_disk_that_cannot_be_written_is_not_called_a_network_problem(tmp_path: Path) -> None:
    source = tmp_path / "read-only"
    source.write_bytes(b"x")
    dest = tmp_path / "tiny.safetensors"

    with source.open("rb") as handle:
        with pytest.raises(ModelDownloadError, match="could not be written to the disk"):
            model_download._write(handle, b"more", dest)
        with pytest.raises(ModelDownloadError, match="Check the free space"):
            model_download._empty(handle, dest)


def test_a_download_that_cannot_be_saved_to_the_disk_is_an_error(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(_descriptor: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("os.fsync", full)

    with pytest.raises(ModelDownloadError, match="No space left on device"):
        fetch(site, tmp_path)

    assert not (tmp_path / "tiny.safetensors").exists()


# --- what a failed connection is called ------------------------------------------------------


def test_a_certificate_that_cannot_be_verified_has_its_own_advice(tmp_path: Path) -> None:
    cause = urllib.error.URLError(ssl.SSLCertVerificationError("self-signed certificate"))

    error = model_download.network_error(tmp_path / "x", "https://huggingface.co/a?t=1", cause)

    assert "the identity of 'https://huggingface.co' could not be verified" in str(error)
    assert "date and the time" in str(error)


def test_a_failed_connection_is_shown_with_its_cause(tmp_path: Path) -> None:
    refused = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    odd = urllib.error.URLError("no host given")

    assert "ConnectionRefusedError" in str(model_download.network_error(tmp_path, "x", refused))
    assert "URLError: 'no host given'" in str(model_download.network_error(tmp_path, "x", odd))
    assert "TimeoutError" in str(model_download.network_error(tmp_path, "x", TimeoutError("slow")))


# --- the file that is named is the one that was written --------------------------------------


def replace_with_a_copy(path: Path) -> None:
    path.unlink()
    path.write_bytes(CONTENT)


def test_a_partial_file_replaced_during_the_download_is_not_given_the_name(
    site: Site, tmp_path: Path
) -> None:
    with pytest.raises(FileChanged):
        fetch(site, tmp_path, progress=lambda _d, _t: replace_with_a_copy(partial(tmp_path)))

    assert not (tmp_path / "tiny.safetensors").exists()


def test_a_partial_file_replaced_during_the_check_is_not_given_the_name(
    site: Site, tmp_path: Path
) -> None:
    with pytest.raises(FileChanged):
        fetch(site, tmp_path, check_progress=lambda _d, _t: replace_with_a_copy(partial(tmp_path)))

    assert not (tmp_path / "tiny.safetensors").exists()


def test_a_partial_file_removed_during_the_check_is_an_error(site: Site, tmp_path: Path) -> None:
    with pytest.raises(FileChanged):
        fetch(site, tmp_path, check_progress=lambda _d, _t: partial(tmp_path).unlink())

    assert not (tmp_path / "tiny.safetensors").exists()


def test_a_file_that_changes_while_it_gets_its_name_is_an_error(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = os.link

    def link_and_touch(source: Path, target: Path) -> None:
        link(source, target)
        os.utime(target, ns=(1, 1))

    monkeypatch.setattr("os.link", link_and_touch)

    with pytest.raises(FileChanged):
        fetch(site, tmp_path)


def no_hard_links(_source: Path, _target: Path) -> None:
    raise OSError(errno.EPERM, "Operation not permitted")


def test_on_a_disk_without_hard_links_the_file_is_renamed(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("os.link", no_hard_links)

    link = fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT
    assert not partial(tmp_path).exists()
    assert link.path == tmp_path / "tiny.safetensors"  # type: ignore[attr-defined]


def test_on_a_disk_without_hard_links_a_file_already_there_is_not_replaced(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("os.link", no_hard_links)
    dest = tmp_path / "tiny.safetensors"

    with pytest.raises(ModelDownloadError, match="already a file with this name"):
        fetch(site, tmp_path, check_progress=lambda _d, _t: dest.write_bytes(b"mine"))

    assert dest.read_bytes() == b"mine"


def test_a_disk_without_locks_does_not_stop_the_download(
    site: Site, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fcntl")

    def no_locks(_descriptor: int, _operation: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr("fcntl.flock", no_locks)

    fetch(site, tmp_path)

    assert (tmp_path / "tiny.safetensors").read_bytes() == CONTENT


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this system")
def test_a_named_pipe_in_place_of_the_partial_file_is_refused_at_once(
    site: Site, tmp_path: Path
) -> None:
    os.mkfifo(partial(tmp_path))

    with pytest.raises(ModelDownloadError, match="could not be opened"):
        fetch(site, tmp_path)

    assert site.asked == []
