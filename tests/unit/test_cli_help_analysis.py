"""The help of `analyze` and `compare` explains every number in plain words, with its label.

Each check looks at the paragraph where the thing is explained, never at the text as a whole.
"""

import pytest

from anima_merger import cli


def raw(capsys: pytest.CaptureFixture[str], command: str) -> str:
    assert cli.main([command, "--help"]) == 0
    return capsys.readouterr().out


def words(text: str) -> str:
    return " ".join(text.split())


def paragraph(text: str, start: str) -> str:
    found = [p for p in text.split("\n\n") if p.lstrip().startswith(start)]
    assert len(found) == 1, f"{len(found)} paragraphs start with {start!r}"
    return words(found[0])


def option(text: str, name: str) -> str:
    """The exit-code line that begins with `name` and its indented continuation lines."""
    lines = text.splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith(f"  {name}"))
    taken = [lines[index]]
    for line in lines[index + 1 :]:
        if not line.startswith("       "):
            break
        taken.append(line)
    return words(" ".join(taken))


def test_analyze_explains_each_part_with_its_reliability(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = raw(capsys, "analyze")
    structure = paragraph(text, "What each part means.")
    assert "Structure (certo)" in structure
    assert "Metadata (certo that the file says it; not verified)" in structure
    assert "merge_type" in structure and "does not interpret them" in structure
    assert "Integrity (certo" in structure and "NaN" in structure and "all zeros" in structure
    assert "information, not an error" in structure
    assert "Norm per block (certo as a number)" in structure
    assert "not what they do" in structure and "da verificare su Anima" in structure


def test_analyze_explains_header_only_and_what_is_not_a_checkpoint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = raw(capsys, "analyze")
    header_only = paragraph(text, "--header-only reads no weights")
    assert "never loads torch" in header_only and "norms" in header_only
    other = paragraph(text, "Not a checkpoint.")
    assert "anima-merger inspect FILE" in other and "anima-merger blockmap FILE" in other
    assert "exits with 1" in other and "fp8 scaled" in other


def test_analyze_documents_the_files_and_the_exit_codes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = raw(capsys, "analyze")
    files = paragraph(text, "Files.")
    for needle in ("schema_version", "Nothing is ever overwritten", "no date", "formula", "null"):
        assert needle in files
    assert "--json FILE" in text and "--csv FILE" in text and "--header-only" in text
    zero = option(text, "0 ")
    assert "results, not errors" in zero
    one = option(text, "1 ")
    assert "LoRA" in one and "rejected" in one
    assert "130" in text and "141" in text


def test_compare_explains_each_number(capsys: pytest.CaptureFixture[str]) -> None:
    text = raw(capsys, "compare")
    numbers = paragraph(text, "What each number means")
    assert "all are certo" in numbers
    for needle in ("delta norm:", "relative distance:", "cosine:", "identical tensors:"):
        assert needle in numbers
    assert "float64" in numbers


def test_compare_says_what_a_distance_does_not_prove(capsys: pytest.CaptureFixture[str]) -> None:
    text = raw(capsys, "compare")
    how = paragraph(text, "How to read it.")
    assert "WHERE the models differ, not WHAT changes" in how
    assert "does not prove that the images will look alike" in how
    assert "da verificare su Anima" in how


def test_compare_explains_the_two_totals_the_order_and_what_is_not_compared(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = raw(capsys, "compare")
    totals = paragraph(text, "Two totals, never one.")
    assert "0.01%" in totals and "dominated" in totals and "llm_adapter" in totals
    order = paragraph(text, "Order and generations.")
    assert "swaps them and says so" in order and "28, 40 and 52 blocks" in order
    assert "never hidden" in order
    assert "analyze" in paragraph(text, "A tensor with NaN")


def test_the_new_commands_are_listed_in_the_top_level_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "analyze" in out and "compare" in out


def test_compare_labels_the_claims_that_are_not_certain(capsys: pytest.CaptureFixture[str]) -> None:
    text = raw(capsys, "compare")
    numbers = paragraph(text, "What each number means")
    assert "very close to 1 (probable, measured on a few pairs only)" in numbers
    totals = paragraph(text, "Two totals, never one.")
    assert "measured on one real pair" in totals and "measured on a real pair" not in totals


def test_compare_says_the_distances_are_float32_and_identical_is_about_stored_bits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = raw(capsys, "compare")
    numbers = paragraph(text, "What each number means")
    assert "same stored bits" in numbers and "-0.0 and 0.0 are different" in numbers
    precision = paragraph(text, "Precision.")
    assert "converted to float32" in precision and "F64" in precision
    assert "shows as 0" in precision
