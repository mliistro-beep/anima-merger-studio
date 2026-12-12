"""What the Preview page needs before an image: the runtime and the two models."""

from pathlib import Path

import pytest

from anima_merger.runtime.model_check import ModelState
from anima_merger.viewmodel import preview_ready
from anima_merger.viewmodel.preview_ready import Readiness, read_readiness, readiness_text


def test_a_ready_runtime_with_both_models_needs_nothing() -> None:
    ready = Readiness(runtime_missing=False, models_missing=())

    assert ready.complete
    assert readiness_text(ready) == ""


def test_what_is_missing_is_said_with_the_way_to_fix_it() -> None:
    text = readiness_text(Readiness(runtime_missing=True, models_missing=("VAE",)))

    assert "runtime" in text and "VAE" in text and "Runtime and models" in text
    assert "VAE" in readiness_text(Readiness(runtime_missing=False, models_missing=("VAE",)))
    assert "runtime" in readiness_text(Readiness(runtime_missing=True, models_missing=()))


def test_settings_that_cannot_be_read_are_said() -> None:
    text = readiness_text(Readiness(runtime_missing=False, models_missing=(), problem="bad file"))

    assert "bad file" in text


def test_the_reading_looks_at_the_install_and_at_each_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Status:
        def __init__(self, label: str, state: ModelState) -> None:
            self.model = type("M", (), {"label": label})()
            self.state = state

    class Context:
        settings = object()
        paths = object()

    monkeypatch.setattr(preview_ready, "load_context", lambda: Context())
    monkeypatch.setattr(preview_ready, "install_pending", lambda *_args: True)
    monkeypatch.setattr(
        preview_ready,
        "model_statuses",
        lambda _settings: (
            Status("Text encoder", ModelState.READY),
            Status("VAE", ModelState.MISSING),
        ),
    )

    assert read_readiness() == Readiness(runtime_missing=True, models_missing=("VAE",))


def test_a_reading_that_fails_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    from anima_merger.core.errors import AnimaMergerError

    def broken() -> object:
        raise AnimaMergerError("the settings file is damaged")

    monkeypatch.setattr(preview_ready, "load_context", broken)

    result = read_readiness()

    assert result.problem == "the settings file is damaged"
    assert not result.complete


def test_a_file_that_cannot_be_read_is_said_in_plain_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Context:
        settings = object()
        paths = object()

    def denied(*_args: object) -> bool:
        raise PermissionError(13, "Permission denied", str(tmp_path / "markers"))

    monkeypatch.setattr(preview_ready, "load_context", lambda: Context())
    monkeypatch.setattr(preview_ready, "install_pending", denied)

    result = read_readiness()

    assert not result.complete
    assert "Permission denied" in result.problem and "markers" in result.problem
    assert "PermissionError" not in readiness_text(result)
