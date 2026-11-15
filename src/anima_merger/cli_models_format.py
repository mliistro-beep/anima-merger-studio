"""The lines the `models` command prints: the state of each model and what each action did.

The help texts are in `cli_models_help`, which the parser can import without pydantic.
"""

import shlex
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_format import format_size, safe_text
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import ModelState
from anima_merger.runtime.settings import LinkedModel

CANCELLED = "Cancelled. Nothing was saved."
DOWNLOAD_CANCELLED = (
    "Cancelled. What was downloaded is kept: run the same command to go on from where it stopped."
)
NO_LINKS = "No model is linked: nothing to verify."
ALL_READY = "All the models for the previews are ready."


@dataclass(frozen=True)
class ModelLine:
    """What `models` shows of one model: its state, its link and the files found for it."""

    model: CatalogModel
    state: ModelState
    link: LinkedModel | None
    candidates: tuple[Path, ...]


def _shown(path: Path) -> str:
    return safe_text(str(path))


def link_command(model: CatalogModel, path: Path | None) -> str:
    """The command that links `path` (FILE when not known) as `model`, ready to paste."""
    target = "FILE" if path is None else shlex.quote(str(path))
    return safe_text(f"anima-merger models link {model.key} {target}")


def _state_lines(line: ModelLine) -> list[str]:
    if line.link is None:
        return ["      not linked"]
    path = _shown(line.link.path)
    if line.state is ModelState.READY:
        return [f"      linked: {path}"]
    if line.state is ModelState.FILE_GONE:
        return [
            f"      linked, but the file is no longer there: {path}",
            "      Put the file back, or link another copy of it.",
        ]
    return [
        f"      linked, but it must be checked again: {path}",
        "      The file changed since it was checked, or this version of the app expects",
        "      another file. Run 'anima-merger models verify' to check its content; if it is",
        "      refused, link another copy.",
    ]


def _candidate_lines(line: ModelLine) -> list[str]:
    if line.state is ModelState.READY:
        return []
    download = f"      or download it: anima-merger models download {line.model.key}"
    if not line.candidates:
        return [f"      to link your copy: {link_command(line.model, None)}", download]
    lines: list[str] = []
    for path in line.candidates:
        lines.append(f"      found: {_shown(path)}")
        if _shown(path) == str(path):
            lines.append(f"      to link it: {link_command(line.model, path)}")
        else:  # shown escaped: a command built from it would name another path
            lines.append(
                "      its path has unusual characters (shown escaped above): type it by "
                f"hand after 'anima-merger models link {line.model.key}'"
            )
    return lines


def status_lines(lines: Sequence[ModelLine]) -> list[str]:
    """The state of every model, the files found for those not ready, and a summary."""
    text = ["Models for the previews:"]
    for line in lines:
        model = line.model
        text.append(f"  {model.key}  {model.label} ({format_size(model.size)})")
        text.extend(_state_lines(line))
        text.extend(_candidate_lines(line))
    waiting = sum(1 for line in lines if line.state is not ModelState.READY)
    text.append(
        ALL_READY if not waiting else f"{waiting} of {len(lines)} models are not ready (see above)."
    )
    return text


def unknown_link_lines(links: Sequence[LinkedModel]) -> list[str]:
    """Links whose name is not a model of this version of the app (an older or newer version
    wrote them, or the file was edited by hand): shown, so that they can be removed."""
    if not links:
        return []
    lines = ["Links this version of the app does not use:"]
    for link in links:
        lines.append(f"  {safe_text(link.key)}: {_shown(link.path)}")
        lines.append(f"      to remove it: {safe_text(f'anima-merger models unlink {link.key}')}")
    return lines


def linked_line(model: CatalogModel, link: LinkedModel) -> str:
    """What `link` says when the file was accepted."""
    return f"Linked {model.label}: {_shown(link.path)}"


def already_linked_line(model: CatalogModel, link: LinkedModel) -> str:
    """What `download` says of a model that is linked and ready."""
    return f"{model.label} is already linked ({_shown(link.path)}): nothing to download."


def download_start_line(model: CatalogModel, url: str, folder: Path) -> str:
    """What `download` says before it starts: what, from which site, into which folder."""
    parts = urllib.parse.urlsplit(url)
    site = safe_text(f"{parts.scheme}://{parts.hostname or ''}")
    return (
        f"Downloading {model.label} ({format_size(model.size)}) from {site} into {_shown(folder)}"
    )


def downloaded_line(model: CatalogModel, link: LinkedModel) -> str:
    """What `download` says when the file arrived and its content was checked."""
    return f"Downloaded and linked {model.label}: {_shown(link.path)}"


def downloaded_not_linked_advice(model: CatalogModel, link: LinkedModel) -> str:
    """What to do when the file arrived but the settings could not be saved."""
    return (
        "The file was downloaded and is in its place: link it with "
        f"'{link_command(model, link.path)}'"
    )


def unlinked_line(label: str, link: LinkedModel) -> str:
    """What `unlink` says when the link was removed."""
    return f"Unlinked {safe_text(label)}: the file {_shown(link.path)} was not touched."


def not_linked_line(label: str) -> str:
    """What `unlink` says when there was no link."""
    return f"{safe_text(label)} is not linked: nothing to remove."


def verified_line(model: CatalogModel, link: LinkedModel) -> str:
    """What `verify` says of a file with the expected content."""
    return f"{model.label}: the file is the expected one ({_shown(link.path)})"


def verify_failed_advice(model: CatalogModel) -> str:
    """What to do about a linked file that `verify` refused (the link is kept)."""
    return (
        f"The link was kept: link another copy with 'anima-merger models link {model.key} "
        f"FILE', or remove the link with 'anima-merger models unlink {model.key}'"
    )
