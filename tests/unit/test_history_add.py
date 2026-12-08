"""Files added to the History by the user: a model with a recipe of this app, a picture with the
settings of this app or of A1111 / Forge. No command runs; the entry says it was added."""

import json
import os
from pathlib import Path

import pytest

from anima_merger.core.recipe import RECIPE_KEY, Recipe
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.core.recipe_lora_fix import LoraFixRecipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.history.add_file import FileNotAddable, add_files, command_of, entry_for_file
from anima_merger.history.journal import append_entry, journal_file, load_journal
from anima_merger.library.named_files import KnownFile
from tests.st_files import write_safetensors
from tests.unit.history_helpers import entry
from tests.unit.recipe_helpers import SHA, recipe_data
from tests.unit.test_png_settings import _png_with_text

MTIME = 1_765_000_000


def merged_file(tmp_path: Path, name: str = "merged.safetensors", **changes: object) -> Path:
    text = json.dumps(recipe_data(**changes))
    path = write_safetensors(tmp_path / name, {"w": ("F32", (1,))}, metadata={RECIPE_KEY: text})
    os.utime(path, (MTIME, MTIME))
    return path


def picture(tmp_path: Path, text: str, name: str = "pic.png") -> Path:
    path = tmp_path / name
    path.write_bytes(_png_with_text("parameters", text))
    return path


def test_a_merged_model_becomes_a_finished_merge_added_at_its_file_time(tmp_path: Path) -> None:
    path = merged_file(tmp_path)
    source = tmp_path / "a.safetensors"
    source.write_bytes(b"x")

    made = entry_for_file(path, known=(), app_version="0.1.0")

    assert (made.command, made.args, made.origin) == ("merge", ("merge",), "added")
    assert (made.outcome, made.exit_code, made.duration_s) == ("finished", 0, 0.0)
    assert made.started.timestamp() == MTIME
    assert made.cwd == tmp_path
    assert [(o.path, o.size) for o in made.outputs] == [(path, path.stat().st_size)]
    # a.safetensors is beside it (found by name: its hash is not claimed); b.safetensors is
    # nowhere, so it is not listed
    assert [(s.path, s.sha256) for s in made.sources] == [(source, None)]


def test_a_source_known_by_its_hash_is_found_elsewhere(tmp_path: Path) -> None:
    path = merged_file(tmp_path)
    elsewhere = tmp_path / "lib" / "renamed.safetensors"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"x")

    made = entry_for_file(path, known=(KnownFile(elsewhere, SHA),), app_version="0.1.0")

    assert [s.path for s in made.sources] == [elsewhere]


def test_a_picture_becomes_a_generate_entry_with_the_models_found(tmp_path: Path) -> None:
    lora = tmp_path / "style_a.safetensors"
    lora.write_bytes(b"x")
    path = picture(tmp_path, "a cat <lora:style_a:0.8>\nSteps: 9, Model: base")

    made = entry_for_file(path, known=(), app_version="0.1.0")

    assert (made.command, made.origin) == ("generate", "added")
    assert [o.path for o in made.outputs] == [path]
    assert [(s.path, s.sha256) for s in made.sources] == [(lora, None)]


@pytest.mark.parametrize(
    ("name", "content", "words"),
    [
        ("plain.safetensors", None, "no recipe"),
        ("pic.png", "", "no settings"),
        ("notes.txt", "hello", ".safetensors"),
        ("model.ckpt", "x", ".safetensors"),
    ],
)
def test_a_file_the_app_did_not_make_is_refused_with_a_reason(
    tmp_path: Path, name: str, content: str | None, words: str
) -> None:
    path = tmp_path / name
    if content is None:
        write_safetensors(path, {"w": ("F32", (1,))})
    elif name.endswith(".png"):
        path.write_bytes(_png_with_text("comment", "nothing"))
    else:
        path.write_text(content)

    with pytest.raises(FileNotAddable, match=words):
        entry_for_file(path, known=(), app_version="0.1.0")


def test_a_damaged_recipe_is_refused(tmp_path: Path) -> None:
    path = write_safetensors(
        tmp_path / "x.safetensors", {"w": ("F32", (1,))}, metadata={RECIPE_KEY: "{bad"}
    )

    with pytest.raises(FileNotAddable, match="recipe"):
        entry_for_file(path, known=(), app_version="0.1.0")


def test_a_missing_file_or_a_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotAddable, match="not a file"):
        entry_for_file(tmp_path / "gone.png", known=(), app_version="0.1.0")
    folder = tmp_path / "pictures.png"
    folder.mkdir()
    with pytest.raises(FileNotAddable, match="not a file"):
        entry_for_file(folder, known=(), app_version="0.1.0")


@pytest.mark.parametrize(
    ("recipe", "command"),
    [
        (
            Recipe.model_construct(),  # type: ignore[call-arg]
            "merge",
        ),
        (
            BakeRecipe.model_construct(),  # type: ignore[call-arg]
            "bake",
        ),
        (
            LoraMergeRecipe.model_construct(operation="lora_merge"),  # type: ignore[call-arg]
            "lora-merge",
        ),
        (
            LoraMergeRecipe.model_construct(operation="lora_resize"),  # type: ignore[call-arg]
            "lora-resize",
        ),
        (
            LoraExtractRecipe.model_construct(),  # type: ignore[call-arg]
            "extract",
        ),
        (
            LoraFixRecipe.model_construct(),  # type: ignore[call-arg]
            "compat-fix",
        ),
    ],
)
def test_the_command_follows_the_kind_of_recipe(recipe: object, command: str) -> None:
    assert command_of(recipe) == command  # type: ignore[arg-type]


# -- adding to the journal --------------------------------------------------------------------


def test_files_are_added_once_and_the_others_said(tmp_path: Path) -> None:
    journal = journal_file(tmp_path / "data")
    path = merged_file(tmp_path)
    plain = write_safetensors(tmp_path / "plain.safetensors", {"w": ("F32", (1,))})

    first = add_files(journal, (path, plain), known=(), app_version="0.1.0")
    second = add_files(journal, (path,), known=(), app_version="0.1.0")

    assert [o.status for o in first] == ["added", "refused"]
    assert "no recipe" in first[1].text
    assert [o.status for o in second] == ["already"]
    assert len(load_journal(journal).entries) == 1


def test_a_file_written_by_an_operation_that_ran_is_already_there(tmp_path: Path) -> None:
    journal = journal_file(tmp_path / "data")
    path = merged_file(tmp_path)
    ran = entry(1, outputs=({"path": path, "size": path.stat().st_size},))
    append_entry(journal, ran)

    (outcome,) = add_files(journal, (path,), known=(), app_version="0.1.0")

    assert outcome.status == "already"


def test_a_file_changed_since_its_entry_is_added_again(tmp_path: Path) -> None:
    journal = journal_file(tmp_path / "data")
    path = merged_file(tmp_path)
    append_entry(journal, entry(1, outputs=({"path": path, "size": 1},)))

    (outcome,) = add_files(journal, (path,), known=(), app_version="0.1.0")

    assert outcome.status == "added"


def test_a_source_found_by_name_only_gets_no_hash(tmp_path: Path) -> None:
    # the recipe names a.safetensors with a SHA-256, but the file beside it is found by its name:
    # nothing says it is the same file, so the History does not give it that hash
    path = merged_file(tmp_path)
    (tmp_path / "a.safetensors").write_bytes(b"x")

    made = entry_for_file(path, known=(), app_version="0.1.0")

    assert [s.sha256 for s in made.sources] == [None]


def test_a_picture_lora_found_by_its_short_hash_gets_the_full_hash(tmp_path: Path) -> None:
    lora = tmp_path / "lib" / "renamed.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(b"x")
    digest = "0123456789" + "f" * 54
    path = picture(
        tmp_path, 'a cat <lora:style_a:0.8>\nSteps: 9, Lora hashes: "style_a: 0123456789"'
    )

    made = entry_for_file(path, known=(KnownFile(lora, digest),), app_version="0.1.0")

    assert [(s.path, s.sha256) for s in made.sources] == [(lora, digest)]


def test_a_picture_with_a_caption_only_is_refused(tmp_path: Path) -> None:
    path = picture(tmp_path, "just a caption someone wrote")

    with pytest.raises(FileNotAddable, match="no settings"):
        entry_for_file(path, known=(), app_version="0.1.0")


def test_the_same_file_through_a_link_is_already_there(tmp_path: Path) -> None:
    journal = journal_file(tmp_path / "data")
    path = merged_file(tmp_path)
    link = tmp_path / "link.safetensors"
    link.symlink_to(path)

    first = add_files(journal, (path,), known=(), app_version="0.1.0")
    second = add_files(journal, (link,), known=(), app_version="0.1.0")

    assert [o.status for o in (*first, *second)] == ["added", "already"]
