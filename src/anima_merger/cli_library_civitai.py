"""The lines of `library civitai`, `library civitai-site` and the Civitai part of `library show`."""

from datetime import datetime
from typing import Final

from anima_merger.cli_format import safe_text
from anima_merger.library.civitai_lookup import Lookup
from anima_merger.library.civitai_parse import ANIMA_BASE
from anima_merger.library.model import CivitaiFacts
from anima_merger.runtime.settings import CivitaiChoice

CIVITAI_OFF: Final = (
    "Civitai is turned off, so nothing was sent. Turn it on with 'anima-merger library "
    "civitai-site both' (or com, or red), or in the Settings of the window. Only the SHA-256 of "
    "the files you look up is sent, to the sites you choose"
)
GIVE_FILE_OR_ALL: Final = "Give a FILE of the Library, or --all for every file (not both)"
_SITE_CHOICES: Final[dict[CivitaiChoice, str]] = {
    "off": "Civitai: off. The Library sends nothing to Civitai.",
    "com": "Civitai: civitai.com only.",
    "red": "Civitai: civitai.red only (it shows models that civitai.com may hide).",
    "both": (
        "Civitai: civitai.com, then civitai.red for the files civitai.com does not have (some "
        "models are hidden on civitai.com, not only adult ones)."
    ),
}


def _domain(item: CivitaiFacts) -> str:
    return f"civitai.{item.site}"


def _date(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9).astimezone().date().isoformat()


def site_choice_lines(choice: CivitaiChoice) -> list[str]:
    return [_SITE_CHOICES[choice]]


def _found_lines(item: CivitaiFacts) -> list[str]:
    name = safe_text(item.model_name or "?")
    if item.version_name is not None:
        name += f" - {safe_text(item.version_name)}"
    kind = "" if item.model_type is None else f", {safe_text(item.model_type)}"
    creator = "" if item.creator is None else f", by {safe_text(item.creator)}"
    how = (
        "same file by SHA-256: certain"
        if item.verified
        else "the answer gave no SHA-256 to compare: probable"
    )
    when = (
        f"from the .civitai.info file of {_date(item.checked_at_ns)}"
        if item.source == "file"
        else f"checked {_date(item.checked_at_ns)}"
    )
    lines = [f"Civitai ({_domain(item)}, {when}, {how}): {name}{kind}{creator}"]
    if not item.model_checked:
        lines.append(
            "  Creator and tags could not be asked: they are asked again at the next search"
        )
    if item.base_model is not None:
        base = safe_text(item.base_model)
        if item.base_model == ANIMA_BASE:
            lines.append(f"  Base model on Civitai: {base}")
        else:
            lines.append(
                f"  Base model on Civitai: {base}, not Anima: made for another model, it may not "
                "work on Anima (probable)"
            )
    if item.trained_words:
        words = ", ".join(safe_text(word) for word in item.trained_words)
        lines.append(f"  Trigger words on Civitai: {words}")
    if item.tags:
        lines.append(f"  Tags on Civitai: {', '.join(safe_text(tag) for tag in item.tags)}")
    lines.append(f"  Link: {item.url}")
    return lines


def civitai_lines(answers: tuple[CivitaiFacts, ...]) -> list[str]:
    """What Civitai said about one file (`civitai_of`)."""
    found = next((item for item in answers if item.found), None)
    if found is not None:
        return _found_lines(found)
    if not answers:
        return ["Civitai: not looked up ('anima-merger library civitai FILE' asks it)."]
    sites = ", ".join(_domain(item) for item in answers)
    when = _date(max(item.checked_at_ns for item in answers))
    return [
        f"Civitai: not found on {sites} (checked {when}). The file may not be published, or "
        "be a private copy; '--refresh' asks again"
    ]


def lookup_lines(lookup: Lookup) -> list[str]:
    """The outcome of `library civitai`."""
    counts = f"Civitai: {lookup.found} found, {lookup.not_found} not found"
    if lookup.skipped:
        counts += f", {lookup.skipped} not in the Library"
    lines = [counts + "."]
    lines += [f"  Not looked up: {safe_text(problem)}" for problem in lookup.problems]
    if lookup.stopped:
        lines.append(
            "The search stopped at the first failed request; the answers received are kept. Run "
            "the command again later: it asks only what is missing"
        )
    if lookup.cancelled:
        lines.append("Stopped: the answers received are kept; run it again to go on.")
    return lines
