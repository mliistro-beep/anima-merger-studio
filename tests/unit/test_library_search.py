"""search: words and filters over the trainings of the Library."""

from pathlib import Path

import pytest

from anima_merger.library.model import LibraryIndex, TagEntry, UserData
from anima_merger.library.runs import runs_of
from anima_merger.library.search import LibraryQuery, search
from tests.unit.library_index_helpers import facts, run_record


def index() -> LibraryIndex:
    return LibraryIndex(
        files=(
            facts(
                "/l/chars/acl/acl.safetensors",
                "acl",
                title="Alice Liddell",
                triggers=("acl",),
                tags=(TagEntry(tag="blue dress", count=3),),
                blocks=28,
                file_format="kohya",
            ),
            facts("/l/styles/ink/ink.safetensors", "ink", blocks=40, file_format="peft"),
            facts("/l/styles/oil/oil.safetensors", "oil", file_format="kohya"),
        ),
        runs=(
            run_record("/l/styles/ink", "ink", data=UserData(type="style", note="Sumi-e brush")),
            run_record(
                "/l/styles/oil", "oil", data=UserData(triggers=("oilpaint",), tags=("warm",))
            ),
        ),
    )


def names(query: LibraryQuery) -> list[str]:
    return [run.name for run in search(runs_of(index()), query)]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (LibraryQuery(), ["acl", "ink", "oil"]),
        (LibraryQuery(text="ALICE"), ["acl"]),
        (LibraryQuery(text="blue  dress"), ["acl"]),
        (LibraryQuery(text="sumi brush"), ["ink"]),
        (LibraryQuery(text="oilpaint"), ["oil"]),
        (LibraryQuery(text="warm"), ["oil"]),
        (LibraryQuery(text="ink.safetensors"), ["ink"]),
        (LibraryQuery(text="nothing"), []),
        (LibraryQuery(lora_type="style"), ["ink"]),
        (LibraryQuery(lora_type="none"), ["acl", "oil"]),
        (LibraryQuery(blocks=40), ["ink"]),
        (LibraryQuery(file_format="kohya"), ["acl", "oil"]),
        (LibraryQuery(folder=Path("/l/styles")), ["ink", "oil"]),
        (LibraryQuery(folder=Path("/l/styles/oil")), ["oil"]),
        (LibraryQuery(text="acl", file_format="peft"), []),
    ],
)
def test_words_and_filters_select_trainings(query: LibraryQuery, expected: list[str]) -> None:
    assert names(query) == expected
