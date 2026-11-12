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


def test_analyze_explains_header_only_and_what_it_refuses(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = raw(capsys, "analyze")
    header_only = paragraph(text, "--header-only reads no weights")
    assert "never loads torch" in header_only and "norms" in header_only
    other = paragraph(text, "Other files.")
    assert "neither an Anima checkpoint nor a LoRA" in other
    assert "anima-merger inspect FILE" in other and "exits with 1" in other
    assert "fp8 scaled" in other and "analysing a LoRA is not available" not in text


def test_analyze_describes_both_kinds_of_file(capsys: pytest.CaptureFixture[str]) -> None:
    text = raw(capsys, "analyze")
    opening = paragraph(text, "Look inside one Anima checkpoint or LoRA")
    assert "checkpoint" in opening and "LoRA" in opening and "healthy" in opening
    assert "The file is looked at as what it is" in opening


def test_analyze_lists_the_sections_of_a_lora_report_in_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    overview = paragraph(raw(capsys, "analyze"), "A LoRA.")
    needles = (
        "the file",
        "the modules",
        "findings",
        "the weights",
        "the effective rank",
        "zero and negligible modules",
        "training settings",
        "tags",
        "trigger candidates",
        "recipe of this app",
    )
    positions = [overview.index(needle) for needle in needles]
    assert positions == sorted(positions)
    assert "'warning: ...'" in overview and "not errors of the command" in overview
    assert "scaled to the strongest block" in overview


def test_analyze_labels_each_lora_claim_with_its_reliability(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parts = paragraph(raw(capsys, "analyze"), "What each LoRA part means.")
    assert "Modules and weights (certo)" in parts
    assert "effective rank" in parts and "smallest rank that holds 90% or 95%" in parts
    assert "What each block does on Anima (da verificare su Anima)" in parts
    assert "not what it changes" in parts
    assert "Declared by the training tool (probabile)" in parts
    assert "not measured on the weights" in parts and "not readable" in parts
    assert "shortened" in parts and "only counted" in parts
    assert "Trigger candidates (probabile)" in parts


def test_analyze_gives_the_real_example_and_the_warning_about_common_tags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parts = paragraph(raw(capsys, "analyze"), "What each LoRA part means.")
    assert "rank-32 character LoRA" in parts and "effective rank at 90% had a median of 16" in parts
    assert "its trigger came from the output name (probabile)" in parts
    assert "common description like 'photo'" in parts


def test_analyze_explains_source_blocks_variants_and_header_only_for_a_lora(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = raw(capsys, "analyze")
    source = paragraph(text, "--source-blocks N")
    assert "LoRAs only" in source and "28, 40 or 52" in source and "guess" in source
    assert "stamp" in source and "da verificare su Anima" in source
    assert "checkpoint" in source and "exit code 1" in source
    variants = paragraph(text, "Variants.")
    assert "LoHa" in variants and "LoKr" in variants and "header" in variants
    header_only = paragraph(text, "With a LoRA, --header-only")
    assert "instant" in header_only and "norms" in header_only and "effective rank" in header_only


def test_analyze_documents_the_lora_json_and_csv(capsys: pytest.CaptureFixture[str]) -> None:
    files = paragraph(raw(capsys, "analyze"), "LoRA files.")
    assert '"kind": "lora"' in files and "its own schema_version" in files
    assert "20 tags per folder" in files and "every setting with its state" in files
    assert "one row per module" in files and "6 significant digits" in files
    assert "empty cell" in files and "null" in files


def test_analyze_shows_its_options_and_the_file_help(capsys: pytest.CaptureFixture[str]) -> None:
    text = words(raw(capsys, "analyze"))
    assert "the checkpoint or LoRA to analyze (only read)" in text
    assert "--source-blocks N" in text and "LoRAs only" in text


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
    assert "not an Anima checkpoint or LoRA" in one and "rejected" in one
    assert "LoRA that cannot be analysed" in one and "--source-blocks" in one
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
    assert "checkpoint or LoRA" in words(out)
    assert "analyze FILE [--header-only] [--source-blocks N]" in words(cli.__doc__ or "")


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
