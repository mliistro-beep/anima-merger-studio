"""The models part of the Runtime and models window: states, files found, jobs and answers."""

import hashlib
from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import ModelState
from anima_merger.runtime.settings import LinkedModel, Settings, load_settings, save_settings
from anima_merger.viewmodel.runtime_models import (
    ModelEntry,
    choice_problem,
    download_job,
    download_question,
    job_end_text,
    link_job,
    model_entries,
    state_text,
    unlink_model,
    verify_job,
)

CONTENT = b"tiny model bytes"
SHA = hashlib.sha256(CONTENT).hexdigest()
TINY = CatalogModel("tiny", "Tiny model", "tiny.safetensors", len(CONTENT), SHA)
OTHER = CatalogModel("other", "Other model", "other.safetensors", 3, "0" * 64)
CATALOG = (TINY, OTHER)


def model_file(folder: Path, content: bytes = CONTENT, name: str = "tiny.safetensors") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return path


def link_of(path: Path, key: str = "tiny") -> LinkedModel:
    info = path.stat()
    return LinkedModel(key=key, path=path, size=info.st_size, sha256=SHA, mtime_ns=info.st_mtime_ns)


def snapshot(
    status: JobStatus, *, code: int | None = 0, errors: tuple[str, ...] = ()
) -> JobSnapshot:
    return JobSnapshot(1, "label", ("models",), status, exit_code=code, error_lines=errors)


def test_a_model_not_linked_lists_the_files_found_on_disk(tmp_path: Path) -> None:
    found = model_file(tmp_path / "krita")
    model_file(tmp_path / "krita" / "sub", b"wrong size")

    entries = model_entries(Settings(), (tmp_path / "krita",), CATALOG)

    assert entries[0] == ModelEntry(TINY, ModelState.MISSING, None, (found,))
    assert entries[1] == ModelEntry(OTHER, ModelState.MISSING, None, ())


def test_a_ready_model_lists_no_other_file(tmp_path: Path) -> None:
    linked = model_file(tmp_path / "mine")
    model_file(tmp_path / "krita")
    settings = Settings(linked_models=(link_of(linked),))

    entry = model_entries(settings, (tmp_path / "krita",), CATALOG)[0]

    assert (entry.state, entry.path, entry.found) == (ModelState.READY, linked, ())


def test_the_linked_file_itself_is_not_offered_again(tmp_path: Path) -> None:
    linked = model_file(tmp_path / "krita")
    other = model_file(tmp_path / "comfy")
    stale = link_of(linked).model_copy(update={"mtime_ns": 1})
    settings = Settings(linked_models=(stale,))

    entry = model_entries(settings, (tmp_path / "krita", tmp_path / "comfy"), CATALOG)[0]

    assert entry.state is ModelState.RECHECK
    assert entry.found == (other,)


@pytest.mark.parametrize(
    ("state", "words"),
    [
        (ModelState.READY, "Ready"),
        (ModelState.RECHECK, "Check again"),
        (ModelState.FILE_GONE, "File not found"),
        (ModelState.MISSING, "Not linked"),
    ],
)
def test_every_state_has_a_word(state: ModelState, words: str) -> None:
    assert state_text(state) == words


@pytest.mark.parametrize(
    ("state", "words"),
    [
        (ModelState.READY, ""),
        (ModelState.RECHECK, "Verify"),
        (ModelState.FILE_GONE, "Choose file"),
        (ModelState.MISSING, "Choose file"),
    ],
)
def test_the_advice_names_the_buttons_of_the_window(state: ModelState, words: str) -> None:
    advice = ModelEntry(TINY, state, None, ()).advice

    assert words in advice
    assert "anima-merger" not in advice


def test_the_advice_of_a_missing_model_mentions_the_files_found() -> None:
    found = ModelEntry(TINY, ModelState.MISSING, None, (Path("/k/tiny.safetensors"),)).advice
    none = ModelEntry(TINY, ModelState.MISSING, None, ()).advice

    assert "Use this" in found and "Download" in found
    assert "Use this" not in none and "Download" in none


def test_a_right_file_passes_the_quick_check(tmp_path: Path) -> None:
    assert choice_problem(TINY, model_file(tmp_path)) is None


@pytest.mark.parametrize(
    ("name", "content", "words"),
    [
        ("tiny.ckpt", CONTENT, ".safetensors"),
        ("tiny.safetensors", b"x", "has 1 bytes"),
        ("gone.safetensors", None, "not found"),
    ],
)
def test_a_wrong_file_is_refused_before_any_job(
    tmp_path: Path, name: str, content: bytes | None, words: str
) -> None:
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)

    problem = choice_problem(TINY, path)

    assert problem is not None and words in problem


def test_the_link_job_runs_models_link_with_the_full_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    spec = link_job(TINY, Path("tiny.safetensors"))

    assert spec.args == ("models", "link", "--", "tiny", str(tmp_path / "tiny.safetensors"))
    assert "Tiny model" in spec.label and "tiny.safetensors" in spec.label


def test_a_name_that_starts_with_a_dash_stays_a_file(tmp_path: Path) -> None:
    spec = link_job(TINY, tmp_path / "-x.safetensors")

    assert spec.args[2] == "--"


def test_the_verify_and_download_jobs() -> None:
    assert verify_job().args == ("models", "verify")
    spec = download_job(TINY)
    assert spec.args == ("models", "download", "--", "tiny")
    assert "Tiny model" in spec.label


def test_the_download_question_says_what_where_and_how_big(tmp_path: Path) -> None:
    from anima_merger.runtime.model_catalog import VAE

    text = download_question(VAE, tmp_path / "models")

    assert VAE.label in text and "253.8 MB" in text
    assert "https://huggingface.co/" in text and str(tmp_path / "models") in text


def test_unlink_removes_the_link_and_keeps_the_file(tmp_path: Path) -> None:
    linked = model_file(tmp_path)
    settings_path = tmp_path / "settings.json"
    save_settings(settings_path, Settings(linked_models=(link_of(linked),)))

    text = unlink_model(settings_path, TINY)

    assert load_settings(settings_path).linked_models == ()
    assert linked.is_file()
    assert "Tiny model" in text and "stays" in text


def test_unlink_of_a_model_not_linked_changes_nothing(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.json"
    save_settings(settings_path, Settings())
    before = settings_path.read_bytes()

    text = unlink_model(settings_path, TINY)

    assert settings_path.read_bytes() == before
    assert "not linked" in text


def test_unlink_with_settings_that_cannot_be_read_says_so(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("{not json", encoding="utf-8")

    text = unlink_model(settings_path, TINY)

    assert settings_path.read_text(encoding="utf-8") == "{not json"
    assert "not unlinked" in text


@pytest.mark.parametrize(
    ("kind", "status", "words"),
    [
        ("link", JobStatus.FINISHED, "is linked"),
        ("link", JobStatus.CANCELLED, "nothing was linked"),
        ("verify", JobStatus.FINISHED, "as they were checked"),
        ("verify", JobStatus.CANCELLED, "stopped"),
        ("download", JobStatus.FINISHED, "downloaded and linked"),
        ("download", JobStatus.CANCELLED, "goes on from where it stopped"),
    ],
)
def test_the_end_of_a_job_in_words(kind: str, status: JobStatus, words: str) -> None:
    code = 0 if status is JobStatus.FINISHED else 130

    assert words in job_end_text(kind, TINY, snapshot(status, code=code))


@pytest.mark.parametrize("kind", ["link", "verify", "download"])
def test_a_failed_job_gives_the_reason_the_command_printed(kind: str) -> None:
    job = snapshot(JobStatus.FAILED, code=1, errors=("anima-merger: error: the reason",))

    text = job_end_text(kind, TINY, job)

    assert "the reason" in text
    assert "anima-merger: error:" not in text


def test_a_failed_job_without_a_reason_points_to_the_queue() -> None:
    text = job_end_text("link", TINY, snapshot(JobStatus.FAILED, code=1))

    assert "Queue" in text


def test_a_verify_that_failed_says_the_links_are_kept() -> None:
    job = snapshot(JobStatus.FAILED, code=1, errors=("anima-merger: error: changed",))

    assert "kept" in job_end_text("verify", None, job)


def test_the_reason_skips_blank_lines_at_the_end() -> None:
    job = snapshot(JobStatus.FAILED, code=1, errors=("anima-merger: error: the reason", "  "))

    assert job_end_text("link", TINY, job).endswith("the reason")
