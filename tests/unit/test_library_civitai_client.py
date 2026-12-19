"""The requests to Civitai: https to civitai.com or civitai.red only, bounded answers."""

import http.client
import io
import json
import ssl
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO

import pytest

from anima_merger.library import civitai_client
from anima_merger.library.civitai_client import (
    CivitaiError,
    CivitaiRefused,
    fetch_json,
    is_civitai_url,
    model_url,
    version_url,
)
from tests.unit.civitai_helpers import SHA


def test_the_addresses_of_the_two_sites() -> None:
    assert version_url("com", SHA) == f"https://civitai.com/api/v1/model-versions/by-hash/{SHA}"
    assert model_url("red", 12) == "https://civitai.red/api/v1/models/12"


@pytest.mark.parametrize(
    "url",
    [
        "https://civitai.com/api/v1/models/1",
        "https://civitai.red/api/v1/models/1",
        "https://www.civitai.com/x",
        "https://CIVITAI.red:443/x",
    ],
)
def test_civitai_addresses_are_allowed(url: str) -> None:
    assert is_civitai_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://civitai.com/x",
        "https://civitai.com.evil.example/x",
        "https://evilcivitai.com/x",
        "https://user@civitai.com/x",
        "https://civitai.com:8443/x",
        "https://civitai.org/x",
        "file:///etc/passwd",
        "https://civitai.com/a b",
        "https://civitai.com:bad/x",
        "https://xn--civita-3za.com/x",
        "https://civitaì.com/x",
    ],
)
def test_other_addresses_are_refused(url: str) -> None:
    assert not is_civitai_url(url)


class _Answer(io.BytesIO):
    pass


def _opener(body: bytes | Exception) -> civitai_client.OpenFn:
    @contextmanager
    def open_url(request: urllib.request.Request, timeout: float) -> Iterator[IO[bytes]]:
        assert request.get_header("User-agent", "").startswith("anima-merger-studio/")
        assert request.get_header("Authorization") is None
        assert timeout == civitai_client.TIMEOUT_SECONDS
        if isinstance(body, Exception):
            raise body
        yield _Answer(body)

    return open_url


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://civitai.com/x", code, "msg", http.client.HTTPMessage(), io.BytesIO(b"")
    )


def test_an_answer_is_read_as_json() -> None:
    url = version_url("com", SHA)
    assert fetch_json(url, open_url=_opener(json.dumps({"id": 1}).encode())) == {"id": 1}


def test_not_found_is_none() -> None:
    assert fetch_json(version_url("com", SHA), open_url=_opener(_http_error(404))) is None


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (_http_error(429), "too many requests"),
        (_http_error(401), "refused"),
        (_http_error(403), "refused"),
        (_http_error(500), "HTTP 500"),
        (urllib.error.URLError(OSError("no route")), "could not be reached"),
        (TimeoutError("slow"), "could not be reached"),
        (http.client.IncompleteRead(b""), "could not be reached"),
        (urllib.error.URLError(ssl.SSLCertVerificationError("bad")), "certificate"),
    ],
)
def test_failures_say_what_to_do(error: Exception, words: str) -> None:
    with pytest.raises(CivitaiError, match=words) as caught:
        fetch_json(version_url("red", SHA), open_url=_opener(error))
    assert "civitai.red" in str(caught.value) and SHA not in str(caught.value)


def test_an_answer_too_long_is_refused() -> None:
    body = b" " * (civitai_client.MAX_ANSWER_BYTES + 1)
    with pytest.raises(CivitaiError, match="too long"):
        fetch_json(version_url("com", SHA), open_url=_opener(body))


@pytest.mark.parametrize("body", [b"<html>", b"\xff\xfe", b"[" * 100_000])
def test_an_answer_that_is_not_json_is_refused(body: bytes) -> None:
    with pytest.raises(CivitaiError, match="not JSON"):
        fetch_json(version_url("com", SHA), open_url=_opener(body))


def test_only_civitai_addresses_are_asked() -> None:
    with pytest.raises(CivitaiError, match="not an address of Civitai"):
        fetch_json("https://example.com/x", open_url=_opener(b"{}"))


def test_a_redirect_must_stay_on_civitai() -> None:
    handler = civitai_client.CheckedRedirects()
    request = urllib.request.Request("https://civitai.com/a")
    headers = http.client.HTTPMessage()
    moved = handler.redirect_request(
        request, io.BytesIO(), 302, "Found", headers, "https://civitai.red/a"
    )
    assert moved is not None and moved.full_url == "https://civitai.red/a"
    with pytest.raises(CivitaiError, match="another site"):
        handler.redirect_request(request, io.BytesIO(), 302, "Found", headers, "https://x.org/a")


def test_the_real_opener_has_no_handler_for_local_files() -> None:
    opener = civitai_client.build_opener()
    names = {type(handler).__name__ for handler in opener.handlers}  # type: ignore[attr-defined]
    assert "FileHandler" not in names and "FTPHandler" not in names
    assert "CheckedRedirects" in names


def test_an_address_that_cannot_be_read_is_refused_without_showing_it() -> None:
    with pytest.raises(CivitaiError, match="^Civitai: this is not an address"):
        fetch_json("https://[bad/x", open_url=_opener(b"{}"))


def test_without_an_opener_the_real_one_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    class Fake:
        def open(self, request: urllib.request.Request, timeout: float) -> IO[bytes]:
            assert timeout == civitai_client.TIMEOUT_SECONDS
            return _Answer(b"[1]")

    monkeypatch.setattr(civitai_client, "build_opener", Fake)
    assert fetch_json(model_url("com", 1)) == [1]


def test_a_refusal_is_its_own_error() -> None:
    with pytest.raises(CivitaiRefused):
        fetch_json(version_url("com", SHA), open_url=_opener(_http_error(403)))


def test_a_slow_answer_stops_at_the_deadline() -> None:
    times = iter(range(0, 10_000, 50))
    body = b"[" + b"1," * 300_000 + b"1]"
    with pytest.raises(CivitaiError, match="too slow"):
        fetch_json(version_url("com", SHA), open_url=_opener(body), clock=lambda: next(times))


def test_a_refused_redirect_closes_the_answer() -> None:
    answer = io.BytesIO(b"x")
    with pytest.raises(CivitaiError):
        civitai_client.CheckedRedirects().redirect_request(
            urllib.request.Request("https://civitai.com/a"),
            answer,
            302,
            "Found",
            http.client.HTTPMessage(),
            "http://civitai.com/a",
        )
    assert answer.closed


def test_an_image_is_read_as_bytes_up_to_its_limit() -> None:
    url = "https://image.civitai.com/a/b/width=1024/1.jpeg"
    assert civitai_client.fetch_bytes(url, max_bytes=4, open_url=_opener(b"abcd")) == b"abcd"
    assert civitai_client.fetch_bytes(url, max_bytes=4, open_url=_opener(_http_error(404))) is None
    with pytest.raises(CivitaiError, match="too long"):
        civitai_client.fetch_bytes(url, max_bytes=3, open_url=_opener(b"abcd"))


def test_an_image_elsewhere_is_not_asked() -> None:
    with pytest.raises(CivitaiError, match="not an address of Civitai"):
        civitai_client.fetch_bytes("https://elsewhere.example/1.jpeg", max_bytes=9)
