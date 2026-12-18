"""The detail of a training on the Library page: General, Training and Tags, and its epochs."""

from pathlib import Path

from anima_merger.library.model import DeclaredSetting, LibraryIndex, TagEntry
from anima_merger.library.runs import Run, runs_of
from anima_merger.viewmodel.library_detail import (
    EpochRow,
    epoch_label,
    epoch_rows,
    general_rows,
    tag_rows,
    training_rows,
)
from tests.unit.library_index_helpers import SHA_A, facts, run_record


def run() -> Run:
    index = LibraryIndex(
        files=(
            facts("/l/acl/acl-000001.safetensors", "acl", epoch=1, size=2048),
            facts(
                "/l/acl/acl.safetensors",
                "acl",
                epoch=2,
                size=2048,
                title="ACL",
                blocks=28,
                blocks_how="guess",
                file_format="kohya",
                modules=280,
                rank_min=4,
                rank_max=8,
                alpha_min=2.0,
                alpha_max=2.0,
                images=20,
                sha256=SHA_A,
                tags=(TagEntry(tag="acl", count=20), TagEntry(tag="smile", count=10)),
                settings=(
                    DeclaredSetting(group="training", key="ss_optimizer", value="AdamW"),
                    DeclaredSetting(group="training", key="ss_seed", value=None),
                    DeclaredSetting(group="noise", key="ss_noise_offset", value="0.03"),
                ),
            ),
        ),
        runs=(run_record("/l/acl", "acl", chosen="acl-000001.safetensors"),),
    )
    return runs_of(index)[0]


def test_general_rows_carry_their_reliability() -> None:
    shown = run().files[1]
    rows = {row.label: row for row in general_rows(shown)}

    assert rows["Real name"].value == "ACL" and rows["Real name"].reliability == "probabile"
    assert rows["Generation"].value.startswith("28 blocks")
    assert rows["Generation"].reliability == "da verificare su Anima"
    assert rows["Format"].value == "kohya" and rows["Format"].reliability == "certo"
    assert rows["Rank"].value == "4-8" and rows["Alpha"].value == "2"
    assert rows["Text encoder part"].value == "no"
    assert rows["SHA-256"].value == SHA_A
    assert rows["File"].value == "/l/acl/acl.safetensors"


def test_an_unreadable_file_shows_its_problem_only() -> None:
    rows = general_rows(facts("/l/b.safetensors", "b", problem="damaged"))
    assert [(row.label, row.value) for row in rows][-1] == ("Not readable as a LoRA", "damaged")
    assert "Format" not in {row.label for row in rows}


def test_a_file_made_by_this_app_says_so() -> None:
    rows = general_rows(facts("/l/a_remap40.safetensors", "a", made_by_app=True, blocks=40))
    assert any(row.label == "Made by this app" for row in rows)


def test_training_rows_are_grouped_and_say_what_cannot_be_read() -> None:
    rows = training_rows(run().files[1])
    assert [(row.label, row.value) for row in rows] == [
        ("Training", ""),
        ("ss_optimizer", "AdamW"),
        ("ss_seed", "not readable"),
        ("Noise and timesteps", ""),
        ("ss_noise_offset", "0.03"),
    ]
    assert rows[0].heading and not rows[1].heading
    assert training_rows(facts("/l/x.safetensors", "x")) == ()


def test_tag_rows_give_the_images_and_the_tags() -> None:
    rows = tag_rows(run().files[1])
    assert [(row.label, row.value) for row in rows] == [
        ("Images of the dataset", "20"),
        ("acl", "20"),
        ("smile", "10"),
    ]


def test_epoch_rows_mark_the_shown_and_the_chosen_epoch() -> None:
    rows = epoch_rows(run())
    assert [(row.name, row.epoch, row.marks) for row in rows] == [
        ("acl-000001.safetensors", "1", ("shown", "chosen")),
        ("acl.safetensors", "2", ()),
    ]
    assert rows[0].size == "2.0 KB"


def test_an_epoch_in_the_drop_down_says_its_number_size_and_marks() -> None:
    rows = epoch_rows(run())

    assert epoch_label(rows[0]) == "acl-000001.safetensors - epoch 1 - 2.0 KB - shown, chosen"
    assert epoch_label(rows[1]) == "acl.safetensors - epoch 2 - 2.0 KB"


def test_an_epoch_without_a_number_leaves_it_out() -> None:
    row = EpochRow(Path("/l/x.safetensors"), "x.safetensors", "", "1.0 KB", ())

    assert epoch_label(row) == "x.safetensors - 1.0 KB"


def test_the_less_common_facts_are_shown_too() -> None:
    rows = {
        row.label: row
        for row in general_rows(facts("/l/x.safetensors", "x", steps=500, variants=("LoHa",)))
    }
    assert rows["Generation"].value == "not known" and rows["Steps"].value == "500"
    assert rows["Format"].value == "LoHa" and rows["Rank"].value == "-"
    long = facts(
        "/l/x.safetensors",
        "x",
        settings=(
            DeclaredSetting(group="tool", key="ss_training_comment", value="x", shortened=True),
        ),
    )
    assert training_rows(long)[1].value == "x (shortened)"
    assert tag_rows(facts("/l/x.safetensors", "x")) == ()


def test_identical_copies_are_named_with_their_folder() -> None:
    copy = Path("/krita/x/acl.safetensors")

    rows = general_rows(facts("/l/acl/acl.safetensors"), (copy,))

    assert rows[-1].value == str(copy)
    assert rows[-1].folder == Path("/krita/x")
    assert rows[-1].label.startswith("Identical copy")
