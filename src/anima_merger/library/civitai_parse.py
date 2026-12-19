"""The answers of Civitai read into `CivitaiFacts`: untrusted data, kept only in a safe shape.

Two answers are read:
- `/api/v1/model-versions/by-hash/<sha256>`: the version of a model that has this file. Its ids
  must be whole numbers, and when its files give a SHA-256, one of them must be the one asked
  (else the answer is about another file and is refused);
- `/api/v1/models/<id>`: the creator and the tags of the model (optional: without it the facts
  of the version are kept).

Texts are escaped and shortened; the description (HTML) and the download address are never read.
Of the images, only the address (https on Civitai), the level and the size are kept, at most
`MAX_CIVITAI_IMAGES` (videos are left out); `library.civitai_images` chooses what to download.
Fields of an unexpected type are left empty instead of failing the whole answer.
"""

from typing import Final

from pydantic import ValidationError

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import escape_for_record
from anima_merger.i18n import N_, t
from anima_merger.library.civitai_client import is_civitai_url
from anima_merger.library.model import (
    CIVITAI_LEVELS,
    MAX_CIVITAI_IMAGES,
    MAX_TEXT_CHARS,
    MAX_URL_CHARS,
    MAX_WORD_CHARS,
    MAX_WORDS,
    CivitaiFacts,
    CivitaiImage,
    CivitaiSite,
)

ANIMA_BASE: Final = "Anima"  # what Civitai calls the base model of Anima LoRAs
_WORD_SEPARATOR: Final = ","
_NO_IDS: Final = N_("without the numbers of the model and of its version")
_UNUSABLE: Final = N_("with texts the Library cannot keep")
_OTHER_FILE: Final = N_("about another file (its SHA-256 is not the one asked)")


class CivitaiAnswerError(AnimaMergerError):
    """Civitai answered something the app cannot use for this file."""


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _line(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return escape_for_record(" ".join(value.split()), limit=MAX_TEXT_CHARS)


def _id(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _flag(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _words(values: object, *, split: bool) -> tuple[str, ...]:
    """Distinct words, in order; with `split`, each text may hold several words (commas)."""
    if not isinstance(values, list):
        return ()
    found: dict[str, None] = {}
    for value in values:
        if not isinstance(value, str):
            continue
        for part in value.split(_WORD_SEPARATOR) if split else (value,):
            if part.strip():
                word = " ".join(part.split())
                found.setdefault(escape_for_record(word, limit=MAX_WORD_CHARS))
    return tuple(found)[:MAX_WORDS]


def _size(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _image(value: object) -> CivitaiImage | None:
    data = _mapping(value)
    url, kind, level = data.get("url"), data.get("type"), data.get("nsfwLevel")
    if not isinstance(url, str) or len(url) > MAX_URL_CHARS or not is_civitai_url(url):
        return None
    if kind is not None and kind != "image":
        return None  # a video, or a kind the app does not know
    known = level if isinstance(level, int) and not isinstance(level, bool) else None
    return CivitaiImage(
        url=url,
        level=known if known in CIVITAI_LEVELS else None,
        width=_size(data.get("width")),
        height=_size(data.get("height")),
    )


def _images(values: object) -> tuple[CivitaiImage, ...]:
    if not isinstance(values, list):
        return ()
    images = (_image(value) for value in values)
    return tuple(image for image in images if image is not None)[:MAX_CIVITAI_IMAGES]


def _hashes_of(answer: dict[str, object]) -> set[str]:
    files = answer.get("files")
    entries = files if isinstance(files, list) else []
    hashes = (_mapping(_mapping(item).get("hashes")).get("SHA256") for item in entries)
    return {value.lower() for value in hashes if isinstance(value, str)}


def _refused(problem: str) -> CivitaiAnswerError:
    """`problem` is already translated."""
    return CivitaiAnswerError(
        t(
            "Civitai answered {problem}, so the answer was not kept. Try again later; if it "
            "happens again, the site may have changed its answers",
            problem=problem,
        )
    )


def not_found(sha256: str, site: CivitaiSite, now_ns: int) -> CivitaiFacts:
    """The facts saying that `site` has no model with this file."""
    return CivitaiFacts(sha256=sha256, site=site, checked_at_ns=now_ns, found=False)


def facts_from_version(answer: object, sha256: str, site: CivitaiSite, now_ns: int) -> CivitaiFacts:
    """The facts of a by-hash answer; CivitaiAnswerError when it cannot be used."""
    data = _mapping(answer)
    version_id, model_id = _id(data.get("id")), _id(data.get("modelId"))
    if version_id is None or model_id is None:
        raise _refused(t(_NO_IDS))
    hashes = _hashes_of(data)
    if hashes and sha256 not in hashes:
        raise _refused(t(_OTHER_FILE))
    model = _mapping(data.get("model"))
    try:
        return CivitaiFacts(
            sha256=sha256,
            site=site,
            checked_at_ns=now_ns,
            found=True,
            model_id=model_id,
            version_id=version_id,
            model_name=_line(model.get("name")),
            version_name=_line(data.get("name")),
            model_type=_line(model.get("type")),
            base_model=_line(data.get("baseModel")),
            nsfw=_flag(model.get("nsfw")),
            verified=bool(hashes),
            trained_words=_words(data.get("trainedWords"), split=True),
            images=_images(data.get("images")),
        )
    except ValidationError as exc:  # a text the index would refuse: never expected after escaping
        raise _refused(t(_UNUSABLE)) from exc


def with_model(facts: CivitaiFacts, answer: object) -> CivitaiFacts:
    """`facts` with the creator and the tags of the model answer, now checked (unchanged when it
    is not the answer about the same model)."""
    data = _mapping(answer)
    if _id(data.get("id")) != facts.model_id:
        return facts
    creator = _line(_mapping(data.get("creator")).get("username"))
    tags = _words(data.get("tags"), split=False)
    return facts.model_copy(update={"creator": creator, "tags": tags, "model_checked": True})
