"""Asking Civitai about the files of the Library: sites in order, answers kept, polite pace."""

from collections.abc import Callable
from pathlib import Path

from anima_merger.core.hashing import HashError
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.library.civitai_client import CivitaiError, CivitaiRefused
from anima_merger.library.civitai_lookup import (
    HashFn,
    Lookup,
    civitai_of,
    look_up,
    lookup_targets,
    sites_of,
    with_lookup,
)
from anima_merger.library.civitai_parse import not_found
from anima_merger.library.model import MAX_CIVITAI, CivitaiFacts, CivitaiSite, LibraryIndex
from tests.unit.civitai_helpers import MODEL_ID, SHA, model_answer, version_answer
from tests.unit.library_index_helpers import facts

A = Path("/l/acl.safetensors")
B = Path("/l/ink.safetensors")
SHA_B = "b" * 64
NOW = 1_000


def index(*files: object) -> LibraryIndex:
    return LibraryIndex(files=files or (facts(str(A)), facts(str(B), "ink")))


class Site:
    """A fake Civitai: answers by address, records what was asked."""

    def __init__(self, answers: dict[str, object | Exception]) -> None:
        self.answers = answers
        self.asked: list[str] = []

    def __call__(self, url: str) -> object | None:
        self.asked.append(url)
        for part, answer in self.answers.items():
            if part in url:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return None


def hashes(mapping: dict[Path, str]) -> HashFn:
    def hash_file(path: Path) -> str:
        return mapping[path]

    return hash_file


def run(
    start: LibraryIndex,
    site: Site,
    paths: tuple[Path, ...] = (A,),
    sites: tuple[CivitaiSite, ...] = ("com", "red"),
    *,
    hash_file: HashFn | None = None,
    refresh: bool = False,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
    pause: Callable[[], None] | None = None,
) -> Lookup:
    return look_up(
        start,
        paths,
        sites,
        fetch=site,
        hash_file=hash_file or hashes({A: SHA, B: SHA_B}),
        now_ns=lambda: NOW,
        refresh=refresh,
        cancel=cancel,
        progress=progress,
        pause=pause,
    )


def test_the_choice_gives_the_sites_in_order() -> None:
    assert sites_of("off") == ()
    assert sites_of("com") == ("com",)
    assert sites_of("red") == ("red",)
    assert sites_of("both") == ("com", "red")


def test_found_on_com_asks_the_model_too_and_not_red() -> None:
    site = Site({"by-hash": version_answer(), f"models/{MODEL_ID}": model_answer()})
    lookup = run(index(), site)
    assert [url.split("/api/v1/")[1] for url in site.asked] == [
        f"model-versions/by-hash/{SHA}",
        f"models/{MODEL_ID}",
    ]
    assert lookup.found == 1 and lookup.not_found == 0 and not lookup.problems
    (answer,) = lookup.answers
    assert answer.site == "com" and answer.creator == "obuyb404"
    assert lookup.hashes[0].sha256 == SHA


def test_not_on_com_then_found_on_red() -> None:
    site = Site({"civitai.red/api/v1/model-versions": version_answer(), "models/": {}})
    lookup = run(index(), site)
    assert [(a.site, a.found) for a in lookup.answers] == [("com", False), ("red", True)]
    assert lookup.found == 1


def test_on_no_site_is_not_found_once_per_site() -> None:
    lookup = run(index(), Site({}))
    assert lookup.not_found == 1 and lookup.found == 0
    assert {(a.site, a.found) for a in lookup.answers} == {("com", False), ("red", False)}


def test_answers_already_kept_are_not_asked_again_unless_refreshed() -> None:
    kept = index().model_copy(
        update={"civitai": (not_found(SHA, "com", 1),), "files": (facts(str(A), sha256=SHA),)}
    )
    site = Site({})
    lookup = run(kept, site)
    assert len(site.asked) == 1 and "civitai.red" in site.asked[0]
    assert lookup.hashes == ()  # the hash was known
    again = Site({})
    run(kept, again, refresh=True)
    assert len(again.asked) == 2


def test_a_file_already_found_asks_nothing() -> None:
    found = CivitaiFacts(sha256=SHA, site="red", checked_at_ns=1, found=True, model_id=1)
    kept = LibraryIndex(files=(facts(str(A), sha256=SHA),), civitai=(found,))
    site = Site({})
    lookup = run(kept, site)
    assert site.asked == [] and lookup.found == 1 and lookup.answers == ()


def test_only_the_chosen_site_is_asked() -> None:
    site = Site({})
    run(index(), site, sites=("red",))
    assert len(site.asked) == 1 and "civitai.red" in site.asked[0]


def test_requests_are_spaced() -> None:
    pauses: list[int] = []
    site = Site({})
    run(index(), site, paths=(A, B), pause=lambda: pauses.append(1))
    assert len(site.asked) == 4 and len(pauses) == 3


def test_a_failing_site_stops_the_search_and_keeps_what_was_received() -> None:
    site = Site({SHA_B: CivitaiError("civitai.com could not be reached")})
    lookup = run(index(), site, paths=(A, B))
    assert lookup.stopped and lookup.not_found == 1
    assert lookup.problems == ("ink.safetensors: civitai.com could not be reached",)
    assert all(a.sha256 == SHA for a in lookup.answers)


def test_an_unusable_answer_skips_that_file_only() -> None:
    site = Site({SHA: {"id": "x"}})
    lookup = run(index(), site, paths=(A, B))
    assert not lookup.stopped and len(lookup.problems) == 1
    assert "acl.safetensors" in lookup.problems[0] and lookup.not_found == 1


def test_the_model_is_asked_once_for_several_files() -> None:
    site = Site({"by-hash": version_answer(), "models/": model_answer()})
    two = {A: SHA, B: SHA}
    run(index(), site, paths=(A, B), hash_file=hashes(two))
    assert sum("models/" in url for url in site.asked) == 1


def test_a_file_that_cannot_be_hashed_is_a_problem() -> None:
    def broken(path: Path) -> str:
        raise HashError(f"{path.name}: unreadable")

    lookup = run(index(), Site({}), hash_file=broken)
    assert lookup.problems == ("acl.safetensors: acl.safetensors: unreadable",)


def test_a_path_not_in_the_index_is_skipped() -> None:
    lookup = run(index(), Site({}), paths=(Path("/elsewhere.safetensors"),))
    assert lookup.skipped == 1 and lookup.answers == ()


def test_cancel_stops_before_the_next_file() -> None:
    asked: list[bool] = []

    def cancel() -> bool:
        asked.append(True)
        return len(asked) > 1

    lookup = run(index(), Site({}), paths=(A, B), cancel=cancel)
    assert lookup.cancelled and lookup.not_found == 1


def test_progress_counts_files() -> None:
    seen: list[tuple[int, int]] = []
    run(index(), Site({}), paths=(A, B), progress=lambda d, t: seen.append((d, t)))
    assert seen == [(1, 2), (2, 2)]


def test_with_lookup_lays_answers_and_hashes_on_the_current_index() -> None:
    lookup = run(index(), Site({}))
    old = not_found(SHA, "com", 1)
    current = index().model_copy(update={"civitai": (old, not_found(SHA_B, "com", 1))})
    merged = with_lookup(current, lookup)
    assert len(merged.civitai) == 3
    assert {a.checked_at_ns for a in merged.civitai if a.sha256 == SHA} == {NOW}
    assert next(f for f in merged.files if f.path == A).sha256 == SHA


def test_with_lookup_does_not_hash_a_file_that_changed_meanwhile() -> None:
    lookup = run(index(), Site({}))
    changed = index(facts(str(A), size=999))
    assert with_lookup(changed, lookup).files[0].sha256 is None


def test_with_lookup_keeps_the_newest_answers_within_the_limit() -> None:
    many = tuple(not_found(f"{i:064x}", "com", 1) for i in range(MAX_CIVITAI))
    lookup = run(index(), Site({}))
    merged = with_lookup(index().model_copy(update={"civitai": many}), lookup)
    assert len(merged.civitai) == MAX_CIVITAI and merged.civitai[-1].checked_at_ns == NOW


def test_civitai_of_gives_the_answers_of_a_file_in_site_order() -> None:
    red = not_found(SHA, "red", 1)
    com = not_found(SHA, "com", 1)
    kept = LibraryIndex(civitai=(red, not_found(SHA_B, "com", 1), com))
    assert civitai_of(kept, SHA) == (com, red)
    assert civitai_of(kept, None) == ()


def test_targets_leave_out_files_made_by_the_app_and_unreadable_ones() -> None:
    kept = index(
        facts(str(A)),
        facts("/l/m.safetensors", "m", made_by_app=True),
        facts("/l/x.safetensors", "x", problem="not a LoRA"),
    )
    assert lookup_targets(kept) == (A,)


def test_no_site_asks_nothing() -> None:
    site = Site({})
    lookup = run(index(), site, sites=())
    assert site.asked == [] and lookup.answers == ()


def test_copies_of_one_file_ask_once_and_save_one_answer_per_site() -> None:
    site = Site({})
    lookup = run(index(), site, paths=(A, B), hash_file=hashes({A: SHA, B: SHA}))
    assert len(site.asked) == 2 and lookup.not_found == 2
    merged = with_lookup(index(), lookup)
    assert LibraryIndex.model_validate(merged.model_dump()) == merged


def test_with_lookup_keeps_the_last_of_two_answers_for_one_site() -> None:
    twice = Lookup(answers=(not_found(SHA, "com", 1), not_found(SHA, "com", 2)))
    (kept,) = with_lookup(index(), twice).civitai
    assert kept.checked_at_ns == 2


def test_a_site_that_refuses_goes_on_to_the_next_site() -> None:
    refused = CivitaiRefused("civitai.com refused the request (HTTP 403)")
    site = Site(
        {
            "civitai.com": refused,
            f"by-hash/{SHA_B}": version_answer(sha=SHA_B),
            "civitai.red/api/v1/model-versions": version_answer(),
        }
    )
    lookup = run(index(), site, paths=(A, B))
    assert not lookup.stopped and lookup.found == 2 and lookup.problems == ()
    assert all(a.site == "red" for a in lookup.answers)  # a refusal is not kept


def test_a_file_refused_everywhere_is_a_problem_not_a_not_found() -> None:
    site = Site({"civitai.com": CivitaiRefused("civitai.com refused the request (HTTP 403)")})
    lookup = run(index(), site, sites=("com",))
    assert lookup.not_found == 0 and lookup.found == 0 and not lookup.stopped
    assert lookup.problems == ("acl.safetensors: civitai.com refused the request (HTTP 403)",)


def test_a_failing_model_answer_does_not_stop_and_is_asked_again_later() -> None:
    site = Site({"by-hash": version_answer(), "models/": CivitaiError("slow down")})
    first = run(index(), site, paths=(A, B))
    assert not first.stopped and first.found == 1
    (answer,) = first.answers
    assert answer.found and not answer.model_checked and answer.creator is None
    later = Site({"models/": model_answer()})
    second = run(with_lookup(index(), first), later)
    assert len(later.asked) == 1 and "models/" in later.asked[0]
    assert second.answers[0].creator == "obuyb404" and second.answers[0].model_checked


def test_a_kept_answer_without_a_model_number_asks_nothing_more() -> None:
    odd = CivitaiFacts(sha256=SHA, site="com", checked_at_ns=1, found=True, model_checked=False)
    site = Site({})
    lookup = run(LibraryIndex(files=(facts(str(A), sha256=SHA),), civitai=(odd,)), site)
    assert site.asked == [] and lookup.found == 1


def test_progress_counts_every_file_even_skipped_ones() -> None:
    seen: list[tuple[int, int]] = []
    run(
        index(),
        Site({}),
        paths=(Path("/x.safetensors"), A),
        progress=lambda d, t: seen.append((d, t)),
    )
    assert seen == [(1, 2), (2, 2)]
