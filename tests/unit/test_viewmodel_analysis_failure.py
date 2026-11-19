"""What the Analysis page says when a read, a comparison or a save fails: the advice of the
command line, in the language of the window, and never a word about a recipe."""

from pathlib import Path

import pytest

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeaderError
from anima_merger.core.io_tensor_data import TensorReadError, TensorValueTooLarge
from anima_merger.i18n import set_language
from anima_merger.viewmodel.analysis_failure import failure_text

FILE = Path("/models/a.safetensors")


def test_a_typed_error_is_its_own_message_with_a_capital() -> None:
    assert failure_text(AnimaMergerError("the file is a VAE"), "analysis") == "The file is a VAE"


def test_a_header_error_gets_the_safetensors_hint_unless_it_has_its_own() -> None:
    plain = failure_text(SafetensorsHeaderError("'/x.ckpt': not a safetensors file."), "analysis")
    own = failure_text(TensorReadError(FILE, "the data ends early"), "analysis")

    assert plain.startswith("'/x.ckpt': not a safetensors file. Only .safetensors files")
    assert own == "'/models/a.safetensors': the data ends early"


def test_a_damaged_tensor_in_a_comparison_says_to_analyze_the_files() -> None:
    damaged = failure_text(TensorReadError(FILE, "the data ends early"), "comparison")
    too_large = failure_text(TensorValueTooLarge(FILE, "a value is too large"), "comparison")

    assert damaged.endswith("Analyze each file in the One file mode to find every damaged tensor.")
    assert "One file" not in too_large


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (FileNotFoundError(2, "No such file", str(FILE)), "was not found. Check the path"),
        (PermissionError(13, "Permission denied", str(FILE)), "permission denied"),
        (IsADirectoryError(21, "Is a directory", str(FILE)), "is a folder, not a file"),
        (OSError(28, "No space left on device", str(FILE)), "No space left on device"),
    ],
)
def test_an_error_of_the_system_names_the_file_and_what_to_do(error: OSError, words: str) -> None:
    text = failure_text(error, "saving")

    assert "'/models/a.safetensors'" in text and words in text


def test_an_error_of_the_system_without_a_file_still_reads_well() -> None:
    assert failure_text(OSError("broken pipe"), "analysis").startswith("A file: broken pipe.")


@pytest.mark.parametrize(
    ("context", "words"),
    [
        ("analysis", "stopped the analysis"),
        ("comparison", "stopped the comparison"),
        ("saving", "stopped the saving"),
    ],
)
def test_an_unexpected_failure_names_what_it_stopped(context: str, words: str) -> None:
    text = failure_text(RuntimeError("boom"), context)  # type: ignore[arg-type]

    assert words in text and "boom" not in text and "recipe" not in text


def test_the_words_are_in_italian_in_an_italian_window() -> None:
    set_language("it")
    try:
        missing = failure_text(FileNotFoundError(2, "No such file", str(FILE)), "saving")
        unexpected = failure_text(RuntimeError("boom"), "saving")
        damaged = failure_text(TensorReadError(FILE, "the data ends early"), "comparison")
    finally:
        set_language("en")

    assert "non è stato trovato" in missing
    assert "ha interrotto il salvataggio" in unexpected
    assert damaged.endswith("per trovare ogni tensore danneggiato.")
