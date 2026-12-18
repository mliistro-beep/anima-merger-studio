"""The table of the Library page: one row per training, filtered like `library list`."""

from pathlib import Path

from anima_merger.library.copies import find_copies
from anima_merger.library.model import LibraryIndex, UserData
from anima_merger.library.runs import runs_of
from anima_merger.viewmodel.library_table import (
    BLOCK_CHOICES,
    COLUMNS,
    FORMAT_CHOICES,
    TYPE_CHOICES,
    Filters,
    column_titles,
    filtered,
    table_rows,
    type_name,
)
from tests.unit.library_index_helpers import facts, run_record


def index() -> LibraryIndex:
    return LibraryIndex(
        files=(
            facts("/l/acl/acl-000001.safetensors", "acl", epoch=1, blocks=28, file_format="kohya"),
            facts(
                "/l/acl/acl.safetensors",
                "acl",
                epoch=2,
                blocks=28,
                file_format="kohya",
                triggers=("acl",),
            ),
            facts("/l/ink/ink.safetensors", "ink", blocks=40, file_format="peft"),
            facts("/l/bad/bad.safetensors", "bad", problem="damaged"),
            facts("/l/r/r_remap40.safetensors", "r_remap40", made_by_app=True, blocks=40),
        ),
        runs=(run_record("/l/ink", "ink", data=UserData(type="style", triggers=("inky",))),),
    )


def test_one_row_per_training_with_its_columns() -> None:
    rows = table_rows(runs_of(index()))

    assert len(COLUMNS) == len(rows[0].cells)
    by_name = {row.cells[0]: row for row in rows}
    assert by_name["acl"].cells == ("acl", "", "28", "2", "acl (proposed)")
    assert by_name["ink"].cells[1] == "Style" and by_name["ink"].cells[4] == "inky"
    assert by_name["bad"].marks == ("not readable",)
    assert by_name["r_remap40"].marks == ("made by this app",)
    assert by_name["acl"].key == (Path("/l/acl"), "acl")


def test_the_filters_are_those_of_the_command() -> None:
    runs = runs_of(index())

    def names(filters: Filters) -> list[str]:
        return [run.name for run in filtered(runs, filters)]

    assert sorted(names(Filters())) == ["acl", "bad", "ink", "r_remap40"]
    assert names(Filters(text="ACL")) == ["acl"]
    assert names(Filters(lora_type="style")) == ["ink"]
    assert "ink" not in names(Filters(lora_type="none"))
    assert sorted(names(Filters(blocks=40))) == ["ink", "r_remap40"]
    assert names(Filters(file_format="peft")) == ["ink"]
    assert names(Filters(folder="/l/acl")) == ["acl"]
    assert names(Filters(folder="  ")) == names(Filters())  # a blank folder is no filter


def test_the_choices_of_the_filters_start_with_any() -> None:
    for choices in (TYPE_CHOICES, BLOCK_CHOICES, FORMAT_CHOICES):
        assert choices[0][1] is None
    assert "none" in [value for _, value in TYPE_CHOICES]
    assert [value for _, value in BLOCK_CHOICES][1:] == [28, 40, 52]


def test_the_column_titles_follow_the_columns() -> None:
    assert column_titles() == COLUMNS  # English: the texts are their own titles


def test_a_type_has_a_name() -> None:
    assert type_name("style") == "Style"


def test_a_training_with_copies_elsewhere_is_marked() -> None:
    sha = "a" * 64
    index = LibraryIndex(
        files=(
            facts("/mine/x/x.safetensors", "x", sha256=sha),
            facts("/krita/x/x.safetensors", "x", sha256=sha),
            facts("/mine/y/y.safetensors", "y"),
        )
    )
    runs = runs_of(index)
    copies = find_copies(runs, (Path("/mine"), Path("/krita")))

    marks = {row.key[0]: row.marks for row in table_rows(runs, copies)}

    assert "copies in other folders" in marks[Path("/mine/x")]
    assert marks[Path("/mine/y")] == ()
    assert all("copies" not in mark for mark in table_rows(runs)[0].marks)
