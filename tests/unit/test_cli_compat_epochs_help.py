"""The help of `compat --epochs`: what it answers, the columns, the thresholds read from the
code, the reliability labels, the errors and the examples."""

import subprocess
import sys

import pytest

from anima_merger import cli, cli_compat_epochs_help
from anima_merger.cli_compat_epochs_args import EPOCH_FOLDER_LIMIT, EPOCHS_MAX, EPOCHS_MIN
from anima_merger.core import compat_epochs_thresholds as t
from tests.unit.test_cli_help import block, exit_line, paragraph

TITLE = "Epochs of one LoRA (--epochs)"


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["compat", "--help"]) == 0
    return capsys.readouterr().out


@pytest.fixture
def part(raw: str) -> str:
    """The section of the epochs: from its title to the end of the description."""
    start = raw.index(TITLE)
    return raw[start : raw.index("\noptions:", start)]


def test_the_section_is_in_the_help_of_compat_and_in_its_own_module(raw: str) -> None:
    assert raw.count(TITLE) == 1
    assert cli_compat_epochs_help.epochs_help_section().startswith(TITLE)


def test_epochs_is_in_the_usage_and_explained(raw: str) -> None:
    assert raw.count("--epochs") >= 4
    assert "[--epochs PATH [PATH ...]]" in raw.replace("\n", " ").replace("  ", " ")


def test_the_main_usage_text_shows_the_command() -> None:
    doc = cli.__doc__ or ""
    assert "compat --epochs PATH [PATH ...]" in doc
    assert "[--strength S] [--weights TEXT] [--source-blocks N]" in doc


def test_what_it_answers(part: str) -> None:
    text = paragraph(part, "What it answers.")
    assert "How does the LoRA change from epoch to epoch" in text
    assert "which epochs are worth a preview" in text
    assert "weights alone" in text and "without generating an image" in text
    assert "only read" in text and "--json or --csv" in text


def test_what_to_give(part: str) -> None:
    text = paragraph(part, "What to give.")
    assert f"up to {EPOCH_FOLDER_LIMIT} files" in text and "sub-folders are not entered" in text
    assert f"{EPOCHS_MIN} to {EPOCHS_MAX} epoch files" in text
    assert "Not together with --lora or --all-pairs (exit code 2)" in text
    assert "--strength, --weights and --source-blocks" in text and "every epoch" in text
    assert "a different strength would look like growth" in text
    assert "--base" in text and "no light" in text


def test_the_order_is_explained(part: str) -> None:
    text = paragraph(part, "Order.")
    for word in ("ss_epoch", "ss_steps", "-000003", "the order you gave", "warning", "refused"):
        assert word in text


@pytest.mark.parametrize(
    "column",
    [
        "epoch",
        "steps",
        "norm",
        "growth",
        "movement",
        "cos prev",
        "cos final",
        "strength",
        "vs base",
    ],
)
def test_every_column_is_explained(part: str, column: str) -> None:
    line = block(part, f"  {column} ")
    assert len(line.split()) > 6, line


def test_the_columns_say_their_reliability_and_the_dash(part: str) -> None:
    table = paragraph(part, "The table")
    assert "certo" in table and "'-'" in table
    assert "probabile" in block(part, "  strength ")
    assert f"{t.STABLE_DIRECTION_COSINE:g}" in block(part, "  strength ")
    assert "per 1000 steps" in block(part, "  growth ") and "per epoch" in block(part, "  growth ")
    assert "about 1000 steps" in block(part, "  growth ")


def test_the_thresholds_are_the_ones_of_the_code(part: str) -> None:
    signals = paragraph(part, "Signals")
    assert f"{t.GROWTH_LIMIT:.0%}" in signals
    assert f"{t.SAME_DIRECTION_COSINE:g}" in signals
    assert f"{t.STABLE_DIRECTION_COSINE:g}" in signals
    assert f"{t.CONCENTRATION_FACTOR:g} times" in signals
    assert "da verificare su Anima" in signals and "first calibration" in signals
    candidates = paragraph(part, "Candidates")
    assert f"{t.SMALL_MOVEMENT:.0%}" in candidates
    assert f"{t.FINAL_STRENGTH_BELOW:g}" in candidates
    assert f"{t.MAX_CANDIDATES}" in candidates
    assert "--strength 0.53" in candidates and "lora-merge" in candidates
    assert "Krita" in candidates and "ComfyUI" in candidates
    assert "previews" in candidates and "da verificare su Anima" in candidates


def test_the_thresholds_are_not_typed_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in (
        ("GROWTH_LIMIT", 0.37),
        ("SAME_DIRECTION_COSINE", 0.911),
        ("STABLE_DIRECTION_COSINE", 0.822),
        ("CONCENTRATION_FACTOR", 4.25),
        ("SMALL_MOVEMENT", 0.43),
        ("FINAL_STRENGTH_BELOW", 0.777),
        ("MAX_CANDIDATES", 9),
    ):
        monkeypatch.setattr(cli_compat_epochs_help, name, value)
    text = cli_compat_epochs_help.epochs_help_section()
    for found in ("37%", "0.911", "0.822", "4.25 times", "43%", "0.777", "at most 9"):
        assert found in text
    # the marks of the cosine (>0.9999) are not thresholds; none of the defaults is left written
    rest = text.replace("0.95)", "").replace(">0.9999", "").replace("<-0.9999", "")
    for old in ("15%", "0.99", "0.95", "1.5 times", "10%"):
        assert old not in rest


def test_the_blocks_the_files_and_the_labels_are_explained(part: str) -> None:
    assert "a * on the blocks a signal names" in paragraph(part, "Blocks")
    files = paragraph(part, "Epochs: files (--json, --csv).")
    assert '"compat_epochs"' in files and "schema_version 1" in files
    assert "thresholds" in files and "no folder name" in files
    assert "one row per epoch and scope" in files and "never overwritten" in files
    assert "before any work" in files
    labels = paragraph(part, "Reliability.")
    assert "certo" in labels and "probabile" in labels and "da verificare su Anima" in labels


def test_the_errors_and_warnings_say_what_to_do(part: str) -> None:
    text = paragraph(part, "Errors and warnings of --epochs")
    for hint in (
        "The same file", "same epoch", "one training", "files of several trainings",
        "every second or third", "the order you gave", "step counts", "could not be measured",
        "diverged", "--base",
    ):  # fmt: skip
        assert hint in text


def test_there_are_two_examples(part: str) -> None:
    assert "anima-merger compat --epochs ~/training/my_lora" in part
    assert "--epochs" in part.split("Examples.")[1]
    second = part.split("Examples.")[1].split("anima-merger compat --epochs")[2]
    assert "--base" in second and "--json" in second
    assert "Ctrl+C is safe" in part


def test_the_exit_codes_say_what_epochs_add(raw: str) -> None:
    assert "epoch" in exit_line(raw, "1") and "DuplicateEpoch" not in raw
    assert "--epochs" in exit_line(raw, "2") and "--all-pairs" in exit_line(raw, "2")
    assert "fewer than 2" in exit_line(raw, "2")
    assert "any light" in exit_line(raw, "0")
    assert "epoch comparison" in exit_line(raw, "0")


def test_the_module_loads_neither_torch_nor_pydantic() -> None:
    code = (
        "import sys, anima_merger.cli_compat_epochs_help, anima_merger.cli_compat_epochs_args;"
        "sys.exit(int('torch' in sys.modules or 'pydantic' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_building_the_parsers_loads_no_torch() -> None:
    code = (
        "import sys; from anima_merger import cli; cli.main(['compat','--help']);"
        "sys.exit(int('torch' in sys.modules))"
    )
    run = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True)
    assert run.returncode == 0


def test_the_help_describes_the_new_refusals_and_marks(part: str) -> None:
    give = paragraph(part, "What to give.")
    assert "A path that does not exist is refused with exit code 2" in give
    table = paragraph(part, "The table")
    assert ">0.9999" in table
    files = paragraph(part, "Epochs: files (--json, --csv).")
    assert "thresholds the report was judged with are in it" in files
    assert "limits" in files
    errors = paragraph(part, "Errors and warnings of --epochs")
    assert "--strength 0" in errors and "set every module to zero" in errors
