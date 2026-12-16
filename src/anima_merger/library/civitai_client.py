"""Requests to the Civitai API, only when the user turned the search on (`library.civitai_lookup`).

Only GET over https to civitai.com or civitai.red (or their sub-domains), on the default port:
the opener has no handler for local files or FTP, and every redirect must stay on these sites.
No key and no cookie is sent: only the address, which holds the SHA-256 of a file, the number
of a model or the address of an image. An answer is read up to `MAX_ANSWER_BYTES` and must be
JSON; an image is read up to the limit its caller gives. Messages never show the
SHA-256 (it is in the address): only the site.
"""

import http.client
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import IO, Final

from anima_merger import __version__
from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.library.model import CivitaiSite

MAX_ANSWER_BYTES: Final = 8 * 1024 * 1024  # a model with many versions answers ~0.2 MB
TIMEOUT_SECONDS: Final = 30.0  # for the connection and for each read
DEADLINE_SECONDS: Final = 120.0  # for the whole answer: a server sending a byte at a time stops
_CHUNK_BYTES: Final = 64 * 1024
_DOMAINS: Final[dict[CivitaiSite, str]] = {"com": "civitai.com", "red": "civitai.red"}
_HTTPS_PORT: Final = 443
_HOST_NAME = re.compile(r"[a-z0-9.-]+")
_NOT_FOUND: Final = 404
_TOO_MANY: Final = 429
_REFUSED: Final = (401, 403)
_CLIENT_ERRORS: Final = (400, 500)  # about this request only (429 is said apart)
_USER_AGENT: Final = f"anima-merger-studio/{__version__}"
_IMAGE_TYPES: Final = "image/png, image/jpeg, image/webp"

OpenFn = Callable[[urllib.request.Request, float], AbstractContextManager[IO[bytes]]]


class CivitaiError(AnimaMergerError):
    """A request to Civitai failed; the message says why and what the user can do."""


class CivitaiItemError(CivitaiError):
    """This request failed (refused, too long, too slow): the next ones may still work."""


class CivitaiRefused(CivitaiItemError):
    """The site refused the request (HTTP 401 or 403): the model may be hidden there."""


def version_url(site: CivitaiSite, sha256: str) -> str:
    """The address of the model version that has the file with this SHA-256."""
    return f"https://{_DOMAINS[site]}/api/v1/model-versions/by-hash/{sha256}"


def model_url(site: CivitaiSite, model_id: int) -> str:
    """The address of a model (its creator and tags)."""
    return f"https://{_DOMAINS[site]}/api/v1/models/{model_id}"


def is_civitai_url(url: str) -> bool:
    """True for an https address of civitai.com or civitai.red (default port, no user name)."""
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
    on_site = any(host == name or host.endswith("." + name) for name in _DOMAINS.values())
    plain = parts.username is None and parts.password is None and port in (None, _HTTPS_PORT)
    return parts.scheme == "https" and on_site and plain


def _site(url: str) -> str:
    """The host of `url` only: the rest holds the SHA-256 the user may not want shown."""
    try:
        return urllib.parse.urlsplit(url).hostname or "Civitai"
    except ValueError:
        return "Civitai"


class CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to another address of Civitai."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not is_civitai_url(newurl):
            fp.close()
            raise CivitaiError(
                t(
                    "{site} sent the app to another site, so it stopped. Nothing was read from "
                    "there",
                    site=_site(req.full_url),
                )
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def build_opener() -> urllib.request.OpenerDirector:
    """An opener for http(s) only: no handler for local files, FTP or data addresses."""
    opener = urllib.request.OpenerDirector()
    handlers: tuple[urllib.request.BaseHandler, ...] = (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        urllib.request.HTTPDefaultErrorHandler(),
        CheckedRedirects(),
        urllib.request.HTTPErrorProcessor(),
    )
    for handler in handlers:
        opener.add_handler(handler)
    return opener


def _open(request: urllib.request.Request, timeout: float) -> AbstractContextManager[IO[bytes]]:
    response: AbstractContextManager[IO[bytes]] = build_opener().open(request, timeout=timeout)
    return response


def _http_error(site: str, code: int) -> CivitaiError:
    if code == _TOO_MANY:
        return CivitaiError(
            t(
                "{site} answered that it received too many requests. Wait a few minutes and try "
                "again: the answers already received are kept",
                site=site,
            )
        )
    if code in _REFUSED:
        return CivitaiRefused(
            t(
                "{site} refused the request (HTTP {code}). The model may be hidden on this "
                "site: try the other site in Settings, or look for it in the browser",
                site=site,
                code=code,
            )
        )
    error = CivitaiItemError if _CLIENT_ERRORS[0] <= code < _CLIENT_ERRORS[1] else CivitaiError
    return error(t("{site} answered HTTP {code}. Try again later", site=site, code=code))


def _network_error(site: str, exc: Exception) -> CivitaiError:
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, ssl.SSLCertVerificationError):
        return CivitaiError(
            t(
                "the identity of {site} could not be verified (its certificate), so nothing was "
                "sent. Check the date of the computer and the network (a proxy may be in the "
                "way)",
                site=site,
            )
        )
    name = type(reason).__name__ if isinstance(reason, BaseException) else type(exc).__name__
    return CivitaiError(
        t(
            "{site} could not be reached ({name}). Check the connection and try again later",
            site=site,
            name=name,
        )
    )


def _read_bytes(
    response: IO[bytes], site: str, clock: Callable[[], float], max_bytes: int
) -> bytes:
    deadline = clock() + DEADLINE_SECONDS
    chunks: list[bytes] = []
    size = 0
    while chunk := response.read(_CHUNK_BYTES):
        chunks.append(chunk)
        size += len(chunk)
        if size > max_bytes:
            raise CivitaiItemError(
                t(
                    "the answer of {site} is too long, so it was not read. Try again later",
                    site=site,
                )
            )
        if clock() > deadline:
            raise CivitaiItemError(
                t(
                    "the answer of {site} came too slowly, so it was not read. Try again later",
                    site=site,
                )
            )
    return b"".join(chunks)


def _get(
    url: str,
    accept: str,
    *,
    max_bytes: int,
    open_url: OpenFn | None,
    timeout: float,
    clock: Callable[[], float],
) -> bytes | None:
    """The body of a GET to Civitai at `url`, or None when it has nothing there (HTTP 404)."""
    site = _site(url)
    if not is_civitai_url(url):
        raise CivitaiError(
            t("{site}: this is not an address of Civitai, so it was not asked", site=site)
        )
    request = urllib.request.Request(  # noqa: S310 - https to Civitai only, checked above
        url, headers={"User-Agent": _USER_AGENT, "Accept": accept}
    )
    try:
        with (open_url or _open)(request, timeout) as response:
            return _read_bytes(response, site, clock, max_bytes)
    except CivitaiError:
        raise
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == _NOT_FOUND:
            return None
        raise _http_error(site, exc.code) from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise _network_error(site, exc) from exc


def fetch_json(
    url: str,
    *,
    open_url: OpenFn | None = None,
    timeout: float = TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> object | None:
    """The JSON answer of Civitai at `url`, or None when it has nothing there (HTTP 404)."""
    body = _get(
        url,
        "application/json",
        max_bytes=MAX_ANSWER_BYTES,
        open_url=open_url,
        timeout=timeout,
        clock=clock,
    )
    if body is None:
        return None
    try:
        answer: object = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise CivitaiError(
            t(
                "the answer of {site} is not JSON (the site may be down for maintenance). Try "
                "again later",
                site=_site(url),
            )
        ) from exc
    return answer


def fetch_bytes(
    url: str,
    *,
    max_bytes: int,
    open_url: OpenFn | None = None,
    timeout: float = TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> bytes | None:
    """The bytes of a picture of Civitai at `url` (at most `max_bytes`), or None (HTTP 404).
    What they are is checked by the caller (`library.civitai_images.image_kind`)."""
    return _get(
        url, _IMAGE_TYPES, max_bytes=max_bytes, open_url=open_url, timeout=timeout, clock=clock
    )
