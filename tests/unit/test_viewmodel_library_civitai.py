"""The Civitai tab of the Library and its choice in Settings, without Qt."""

from pathlib import Path
from typing import Any

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.library.civitai_parse import facts_from_version, not_found, with_model
from anima_merger.library.index_file import load_index, save_index
from anima_merger.library.model import CivitaiFacts, LibraryIndex
from anima_merger.runtime.settings import load_settings
from anima_merger.viewmodel.library_civitai import (
    civitai_end_text,
    civitai_job,
    civitai_view,
    set_civitai_sites,
    use_civitai_words,
)
from anima_merger.viewmodel.library_detail import PROBABLE
from tests.unit.civitai_helpers import SHA, model_answer, version_answer
from tests.unit.library_index_helpers import facts

NOW = 1_764_806_400 * 10**9
FILE = facts("/l/acl.safetensors", sha256=SHA)


def found(**changes: Any) -> CivitaiFacts:
    return with_model(
        facts_from_version(version_answer(**changes), SHA, "red", NOW), model_answer()
    )


def test_the_choice_is_saved_at_once(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    assert set_civitai_sites(path, "both").civitai_sites == "both"
    assert load_settings(path).civitai_sites == "both"


def test_the_job_asks_one_file_or_all_and_again_on_request() -> None:
    assert civitai_job(Path("/l/a.safetensors")).args == (
        "library",
        "civitai",
        "/l/a.safetensors",
    )
    assert civitai_job(None).args == ("library", "civitai", "--all")
    assert civitai_job(Path("/l/a.safetensors"), refresh=True).args[-1] == "--refresh"
    assert "Civitai" in civitai_job(None).label


def test_off_says_where_to_turn_it_on_and_blocks_the_search() -> None:
    view = civitai_view((), "off", FILE)
    assert not view.can_search and "Settings" in view.note and view.url is None


def test_never_asked_invites_to_look_up() -> None:
    view = civitai_view((), "both", FILE)
    assert view.can_search and "Look up" in view.note and view.rows == ()


def test_no_file_selected_still_lets_the_whole_library_be_looked_up() -> None:
    view = civitai_view((), "both", None)
    assert view.can_search and not view.has_file and view.rows == ()
    assert not civitai_view((), "off", None).can_search


def test_found_shows_rows_link_and_words() -> None:
    view = civitai_view((found(),), "both", FILE)
    values = {row.label: row.value for row in view.rows}
    assert values["Site"] == "civitai.red" and values["Creator"] == "obuyb404"
    assert values["Model"] == "Not Artists Styles" and values["Base model"] == "Anima"
    assert "abstractionism" in values["Trigger words"]
    assert view.url is not None and view.url.startswith("https://civitai.red/models/")
    assert view.words == ("abstractionism", "brush stroke", "traditional media")
    assert all(row.reliability for row in view.rows if row.label != "Checked")


def test_an_answer_read_from_an_info_file_says_so() -> None:
    from_file = found().model_copy(update={"source": "file", "site": "com"})

    values = {row.label: row.value for row in civitai_view((from_file,), "off", FILE).rows}

    assert values["Source"] == "the .civitai.info file beside the LoRA (no network)"
    assert "File date" in values and "Checked" not in values


def test_an_answer_of_a_search_says_so() -> None:
    values = {row.label: row.value for row in civitai_view((found(),), "both", FILE).rows}

    assert values["Source"] == "a search of this app" and "Checked" in values


def test_another_base_model_is_a_warning() -> None:
    view = civitai_view((found(baseModel="Pony"),), "both", FILE)
    assert "not Anima" in view.note


def test_an_unverified_answer_is_probable() -> None:
    bare = facts_from_version(version_answer(files=[]), SHA, "com", NOW)
    view = civitai_view((bare,), "com", FILE)
    assert {row.reliability for row in view.rows if row.label == "Model"} == {PROBABLE}


def test_a_missing_creator_says_it_is_asked_again() -> None:
    unchecked = found().model_copy(update={"model_checked": False, "creator": None})
    assert "asked again" in civitai_view((unchecked,), "both", FILE).note


def test_not_found_lists_the_sites() -> None:
    answers = (not_found(SHA, "com", NOW), not_found(SHA, "red", NOW))
    view = civitai_view(answers, "both", FILE)
    assert "civitai.com, civitai.red" in view.note and view.rows == () and view.can_search
    assert view.answered and civitai_view((found(),), "both", FILE).answered
    assert not civitai_view((), "both", FILE).answered


def test_a_file_made_by_this_app_is_said() -> None:
    made = facts("/l/m.safetensors", made_by_app=True)
    assert "this app" in civitai_view((), "both", made).note


@pytest.mark.parametrize(
    ("status", "words", "error"),
    [
        (JobStatus.FINISHED, "done", False),
        (JobStatus.CANCELLED, "kept", False),
        (JobStatus.FAILED, "failed", True),
    ],
)
def test_end_texts(status: JobStatus, words: str, error: bool) -> None:
    lines = ("anima-merger: error: failed to reach",)
    job = JobSnapshot(1, "civitai", ("library", "civitai"), status, exit_code=1, error_lines=lines)
    text, is_error = civitai_end_text(job)
    assert words in text and is_error == error


def test_the_words_of_civitai_become_the_trigger_words_of_the_training(tmp_path: Path) -> None:
    index_path = tmp_path / "library.json"
    save_index(index_path, LibraryIndex(files=(FILE,)))
    changed = use_civitai_words(index_path, FILE.path, ("a", "b"), lambda _p: SHA)
    assert changed.runs[0].data.triggers == ("a", "b")
    assert load_index(index_path) == changed


def test_the_image_choices_are_saved_and_a_lower_limit_deletes_after(tmp_path: Path) -> None:
    from anima_merger.library.civitai_images import image_name, images_dir_of
    from anima_merger.library.index_file import library_file
    from anima_merger.library.model import CivitaiImage
    from anima_merger.runtime.paths import RuntimePaths
    from anima_merger.viewmodel.library_civitai_images import (
        prune_civitai_images,
        save_civitai_images,
    )

    data = tmp_path / "data"
    environ = {"ANIMA_MERGER_DATA_DIR": str(data)}
    settings_path = tmp_path / "settings.json"
    images = (
        CivitaiImage(url="https://image.civitai.com/k/a/0.jpeg", level=1),
        CivitaiImage(url="https://image.civitai.com/k/b/1.jpeg", level=8),
    )
    answer = CivitaiFacts(sha256=SHA, site="com", checked_at_ns=1, found=True, images=images)
    data.mkdir()
    save_index(library_file(data), LibraryIndex(files=(FILE,), civitai=(answer,)))
    folder = images_dir_of(RuntimePaths(data).civitai_images_dir, SHA)
    folder.mkdir(parents=True)
    for position, item in enumerate(images):
        (folder / image_name("com", position, item, "png")).write_bytes(b"x")

    with pytest.raises(Exception, match="adult"):
        save_civitai_images(settings_path, limit="X")
    adult = save_civitai_images(settings_path, limit="X", adult=True)
    assert adult.settings.civitai_image_limit == "X" and not adult.lowered
    locked = save_civitai_images(settings_path, adult=False)
    assert locked.settings.civitai_image_limit == "PG-13" and locked.lowered
    assert load_settings(settings_path).civitai_adult is False
    assert len(list(folder.iterdir())) == 2  # saving deletes nothing: the prune does

    outcome = prune_civitai_images(locked.settings, environ=environ, home=tmp_path)

    assert outcome.removed == 1 and len(list(folder.iterdir())) == 1
    off = save_civitai_images(settings_path, on=False)
    assert not off.settings.civitai_images and not off.lowered
