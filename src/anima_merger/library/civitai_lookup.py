"""`look_up`: ask Civitai about files of the Library, by SHA-256, only when the user asks.

For each file, its SHA-256 (the one the index knows, else computed now), then each chosen site in
order (`sites_of`): an answer already kept is used without asking again (unless `refresh`); the
first site that has the file ends the search for it, and its model is asked once for the
creator and the tags. A "not found" is kept per site, so choosing another site later asks it.

Requests are spaced by `pause()`. A failing request (`CivitaiError`: no connection, too many
requests) stops the whole search, keeping what was received; an answer that cannot be used is a
problem of that file only. `with_lookup` lays the result on the index as it is when saving, so a
change made meanwhile by the window or another command is not lost.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.library.civitai_client import (
    CivitaiError,
    CivitaiRefused,
    model_url,
    version_url,
)
from anima_merger.library.civitai_parse import (
    CivitaiAnswerError,
    facts_from_version,
    not_found,
    with_model,
)
from anima_merger.library.model import (
    CIVITAI_SITES,
    MAX_CIVITAI,
    CivitaiFacts,
    CivitaiSite,
    FileFacts,
    LibraryIndex,
)
from anima_merger.runtime.settings import CivitaiChoice

FetchFn = Callable[[str], object | None]
HashFn = Callable[[Path], str]
_SITES_OF: dict[CivitaiChoice, tuple[CivitaiSite, ...]] = {
    "off": (),
    "com": ("com",),
    "red": ("red",),
    "both": ("com", "red"),
}


def sites_of(choice: CivitaiChoice) -> tuple[CivitaiSite, ...]:
    """The sites to ask, in order, for the choice of the settings."""
    return _SITES_OF[choice]


@dataclass(frozen=True)
class Lookup:
    answers: tuple[CivitaiFacts, ...] = ()  # received now
    hashes: tuple[FileFacts, ...] = ()  # files hashed now, with their SHA-256
    found: int = 0
    not_found: int = 0
    skipped: int = 0  # not in the index
    problems: tuple[str, ...] = ()  # one line per file that could not be looked up
    stopped: bool = False  # a request failed: the files after it were not looked up
    cancelled: bool = False


_MODEL_FAILED: Final = object()  # a model that could not be asked in this search


@dataclass
class _Search:
    """The state of one search (mutable while it runs, returned as a frozen `Lookup`).

    `kept` starts as the answers of the index and takes each answer received, so copies of one
    file are asked once."""

    kept: dict[tuple[str, CivitaiSite], CivitaiFacts]
    fetch: FetchFn
    pause: Callable[[], None] | None
    now_ns: Callable[[], int]
    refresh: bool
    received: dict[tuple[str, CivitaiSite], CivitaiFacts] = field(default_factory=dict)
    models: dict[tuple[CivitaiSite, int], object] = field(default_factory=dict)
    asked: set[tuple[str, CivitaiSite]] = field(default_factory=set)
    requests: int = 0

    def ask(self, url: str) -> object | None:
        if self.requests and self.pause is not None:
            self.pause()
        self.requests += 1
        return self.fetch(url)

    def keep(self, facts: CivitaiFacts) -> CivitaiFacts:
        key = (facts.sha256, facts.site)
        self.kept[key] = self.received[key] = facts
        return facts

    def model(self, facts: CivitaiFacts) -> CivitaiFacts:
        """`facts` with the creator and the tags; when the model cannot be asked, the version
        is kept and marked, so that a later search asks the model again."""
        if facts.model_id is None:
            return facts
        key = (facts.site, facts.model_id)
        if key not in self.models:
            try:
                self.models[key] = self.ask(model_url(facts.site, facts.model_id))
            except CivitaiError:
                self.models[key] = _MODEL_FAILED
        answer = self.models[key]
        if answer is _MODEL_FAILED:
            return facts.model_copy(update={"model_checked": False})
        return with_model(facts, answer)

    def site(self, sha256: str, site: CivitaiSite) -> CivitaiFacts:
        """The answer of `site` about the file, kept or asked now: CivitaiRefused when the site
        refuses, CivitaiError when the search must stop."""
        key = (sha256, site)
        kept = self.kept.get(key)
        if kept is not None and (not self.refresh or key in self.asked):
            if kept.found and not kept.model_checked:
                return self.keep(self.model(kept))
            return kept
        self.asked.add(key)
        answer = self.ask(version_url(site, sha256))
        if answer is None:
            return self.keep(not_found(sha256, site, self.now_ns()))
        found = self.keep(facts_from_version(answer, sha256, site, self.now_ns()))
        return self.keep(self.model(found))

    def file(self, sha256: str, sites: tuple[CivitaiSite, ...]) -> bool | None:
        """Whether one of `sites` has the file; None when every site that does not have it
        refused (the first refusal is raised then)."""
        if not self.refresh:
            for site in sites:
                kept = self.kept.get((sha256, site))
                if kept is not None and kept.found:
                    self.site(sha256, site)  # asks the model again if it could not be asked
                    return True
        refused: CivitaiRefused | None = None
        for site in sites:
            try:
                if self.site(sha256, site).found:
                    return True
            except CivitaiRefused as exc:
                refused = refused or exc
        if refused is not None:
            raise refused
        return False


def _hash(facts: FileFacts, hash_file: HashFn) -> tuple[str, bool]:
    if facts.sha256 is not None:
        return facts.sha256, False
    return hash_file(facts.path), True


@dataclass
class _Tally:
    hashed: list[FileFacts] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    found: int = 0
    not_found: int = 0
    skipped: int = 0
    stopped: bool = False


def _one(
    facts: FileFacts,
    sites: tuple[CivitaiSite, ...],
    search: _Search,
    hash_file: HashFn,
    tally: _Tally,
) -> None:
    """Look up one file; sets `tally.stopped` when the search must stop."""
    try:
        sha256, new = _hash(facts, hash_file)
    except (AnimaMergerError, OSError) as exc:
        tally.problems.append(f"{facts.name}: {exc}")
        return
    if new:
        tally.hashed.append(facts.model_copy(update={"sha256": sha256}))
    try:
        has_it = search.file(sha256, sites)
    except CivitaiRefused as exc:
        tally.problems.append(f"{facts.name}: {exc}")
        return
    except CivitaiError as exc:
        tally.problems.append(f"{facts.name}: {exc}")
        tally.stopped = True
        tally.found += any(a.found and a.sha256 == sha256 for a in search.received.values())
        return
    except CivitaiAnswerError as exc:
        tally.problems.append(f"{facts.name}: {exc}")
        return
    if has_it:
        tally.found += 1
    else:
        tally.not_found += 1


def look_up(
    index: LibraryIndex,
    paths: Iterable[Path],
    sites: tuple[CivitaiSite, ...],
    *,
    fetch: FetchFn,
    hash_file: HashFn,
    now_ns: Callable[[], int],
    refresh: bool = False,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
    pause: Callable[[], None] | None = None,
) -> Lookup:
    """Ask `sites` about the files `paths` of `index` (see the module text)."""
    if not sites:
        return Lookup()
    files = {item.path: item for item in index.files}
    kept = {(item.sha256, item.site): item for item in index.civitai}
    search = _Search(kept, fetch, pause, now_ns, refresh)
    todo = tuple(paths)
    tally = _Tally()
    cancelled = False
    for done, path in enumerate(todo, start=1):
        if cancel is not None and cancel():
            cancelled = True
            break
        facts = files.get(path)
        if facts is None:
            tally.skipped += 1
        else:
            _one(facts, sites, search, hash_file, tally)
        if tally.stopped:
            break
        if progress is not None:
            progress(done, len(todo))
    return Lookup(
        answers=tuple(search.received.values()),
        hashes=tuple(tally.hashed),
        found=tally.found,
        not_found=tally.not_found,
        skipped=tally.skipped,
        problems=tuple(tally.problems),
        stopped=tally.stopped,
        cancelled=cancelled,
    )


def with_lookup(index: LibraryIndex, lookup: Lookup) -> LibraryIndex:
    """`index` (as it is now) with the answers and the hashes of `lookup`. A hash is laid only on
    a file that did not change since it was hashed; the newest answers are kept within
    `MAX_CIVITAI`."""
    received = {(item.sha256, item.site): item for item in lookup.answers}  # the last wins
    kept = (a for a in index.civitai if (a.sha256, a.site) not in received)
    answers = (*kept, *received.values())
    hashed = {(item.path, item.size, item.mtime_ns): item.sha256 for item in lookup.hashes}
    files = tuple(
        item.model_copy(update={"sha256": hashed[(item.path, item.size, item.mtime_ns)]})
        if item.sha256 is None and (item.path, item.size, item.mtime_ns) in hashed
        else item
        for item in index.files
    )
    return index.model_copy(update={"civitai": answers[-MAX_CIVITAI:], "files": files})


def civitai_of(index: LibraryIndex, sha256: str | None) -> tuple[CivitaiFacts, ...]:
    """The answers kept about the file with this SHA-256, civitai.com first."""
    if sha256 is None:
        return ()
    found = {item.site: item for item in index.civitai if item.sha256 == sha256}
    return tuple(found[site] for site in CIVITAI_SITES if site in found)


def lookup_targets(index: LibraryIndex) -> tuple[Path, ...]:
    """The files `--all` looks up: LoRAs that could be read, not those made by this app."""
    return tuple(item.path for item in index.files if item.problem is None and not item.made_by_app)
