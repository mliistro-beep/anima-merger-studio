"""cli_format: the text of the inspect command, built without printing."""

import unicodedata
from pathlib import Path

import pytest

from anima_merger.cli_format import (
    describe,
    format_size,
    format_summary,
    report_lines,
    safe_text,
    warning_lines,
)
from anima_merger.core.inspect import (
    CheckpointDetail,
    FileKind,
    FileReport,
    InspectResult,
    LoraDetail,
)

LORA = LoraDetail(
    file_format="kohya",
    dit_modules=10,
    text_encoder_modules=0,
    rank_min=4,
    rank_max=4,
    scale_min=0.5,
    scale_max=0.5,
    has_adaln=False,
    has_extra_modules=False,
    metadata_alpha=None,
    metadata_alpha_unreadable=False,
    metadata_alpha_disagrees=False,
)


def _report(
    kind: FileKind = FileKind.NOT_ANIMA,
    group: str = "not-anima",
    *,
    name: str = "m.safetensors",
    size: int | None = 1000,
    **kwargs: object,
) -> FileReport:
    return FileReport(
        path=Path("/models") / name,
        size_bytes=size,
        tensor_count=3,
        kind=kind,
        group=group,
        **kwargs,  # type: ignore[arg-type]
    )


def _lora(**changes: object) -> FileReport:
    detail = LoraDetail(**{**LORA.__dict__, **changes})
    return _report(FileKind.LORA, "kohya", lora=detail)


def _result(*reports: FileReport, **kwargs: tuple[Path, ...]) -> InspectResult:
    fields = {"skipped_links": (), "ignored": (), "unreadable_folders": (), **kwargs}
    return InspectResult(reports=reports, **fields)


# --- safe_text ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("plain name.safetensors", "plain name.safetensors"),
        ("\x1b[31mred", "\\x1b[31mred"),
        ("a\nb\rc\td", "a\\x0ab\\x0dc\\x09d"),
        ("nul\x00", "nul\\x00"),
        ("del\x7f", "del\\x7f"),
        ("c1\x9b", "c1\\x9b"),
        ("line" + chr(0x2028) + "sep" + chr(0x2029), "line\\u2028sep\\u2029"),
        ("flip" + chr(0x202E), "flip\\u202e"),
        ("lone\udc80", "lone\\udc80"),
        ("zero" + chr(0x200B) + "width", "zero\\u200bwidth"),
        ("joiner" + chr(0x200D) + chr(0xFEFF) + chr(0x2060), "joiner\\u200d\\ufeff\\u2060"),
        ("tag" + chr(0xE0041), "tag\\U000e0041"),
        ("soft" + chr(0xAD) + "hyphen", "soft\\xadhyphen"),
        ("bidi" + chr(0x2066) + chr(0x061C), "bidi\\u2066\\u061c"),
        ("café モデル \U0001f600", "café モデル \U0001f600"),
        ("", ""),
    ],
)
def test_safe_text_escapes_what_could_drive_a_terminal(raw: str, expected: str) -> None:
    assert safe_text(raw) == expected


def test_every_format_character_is_escaped_and_ordinary_text_is_not() -> None:
    for code in range(0x110000):
        char = chr(code)
        category = unicodedata.category(char)
        if category == "Cf":
            assert safe_text(char) != char, hex(code)
    for text in (
        "caf\u00e9 na\u00efve \u00fcber",
        "\u30e2\u30c7\u30eb\u3068\u753b\u50cf",
        "\U0001f600",
    ):
        assert safe_text(text) == text


def test_safe_text_output_is_printable_and_encodable() -> None:
    text = safe_text("".join(chr(c) for c in range(0x100)) + "\udcff")
    assert not any(unicodedata.category(char) == "Cc" for char in text)
    text.encode("utf-8")


# --- format_size -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (None, "-"),
        (0, "0 B"),
        (999, "999 B"),
        (1000, "1.0 KB"),
        (56_000_000, "56.0 MB"),
        (1_234_000_000, "1.2 GB"),
        (999_960, "1.0 MB"),
        (3_500_000_000_000, "3.5 TB"),
        (5_000_000_000_000_000, "5000.0 TB"),
    ],
)
def test_sizes_use_powers_of_1000(size: int | None, expected: str) -> None:
    assert format_size(size) == expected


# --- describe ----------------------------------------------------------------------------


def test_a_checkpoint_shows_blocks_and_variant() -> None:
    plain = CheckpointDetail(28, "anima-2b", None, "net.", ("BF16",))
    variant = CheckpointDetail(28, "anima-2b", "semantic-connector", "net.", ("BF16",))
    assert describe(_report(FileKind.CHECKPOINT, "c", checkpoint=plain)) == "28 blocks"
    assert (
        describe(_report(FileKind.CHECKPOINT, "c", checkpoint=variant))
        == "28 blocks, variant semantic-connector"
    )


def test_an_unsupported_generation_shows_its_block_count() -> None:
    detail = CheckpointDetail(30, None, None, None, ("BF16",))
    report = _report(FileKind.UNSUPPORTED_GENERATION, "u", checkpoint=detail)
    assert describe(report) == "30 blocks"


def test_a_lora_beyond_every_known_generation_says_so() -> None:
    unknown = CheckpointDetail(None, None, None, None, ("BF16",))
    report = _report(
        FileKind.UNSUPPORTED_GENERATION, "unsupported-lora-unknown", checkpoint=unknown
    )
    assert describe(report) == "LoRA, more blocks than any known generation"


def test_a_lora_above_28_blocks_says_at_least_and_a_28_one_says_nothing() -> None:
    assert describe(_lora(min_blocks=40, min_generation="anima-2.9b")) == (
        "kohya, at least 40 blocks, rank 4, scale 0.5"
    )
    assert describe(_lora(min_blocks=52, min_generation="anima-3.8b")).startswith(
        "kohya, at least 52 blocks"
    )
    assert describe(_lora(min_blocks=28, min_generation="anima-2b")) == "kohya, rank 4, scale 0.5"
    assert describe(_lora(min_blocks=None, min_generation=None)) == "kohya, rank 4, scale 0.5"


def test_a_lora_of_a_known_but_unusable_generation_says_at_least() -> None:
    detail = CheckpointDetail(64, None, None, None, ("BF16",))
    report = _report(FileKind.UNSUPPORTED_GENERATION, "unsupported-lora-64", checkpoint=detail)
    assert describe(report) == "LoRA, at least 64 blocks"


def test_the_semantic_connector_gets_a_plain_warning() -> None:
    detail = CheckpointDetail(52, "anima-3.8b", "semantic-connector", "net.", ("BF16",))
    (line,) = warning_lines(_report(FileKind.CHECKPOINT, "c", checkpoint=detail))
    assert line.startswith("    warning: ")
    assert "Qwen3.5 4B text encoder" in line and "ComfyUI/Forge nodes" in line
    assert "never merged or remapped" in line


def test_a_plain_checkpoint_has_no_warning() -> None:
    detail = CheckpointDetail(52, "anima-3.8b", None, "net.", ("BF16",))
    assert warning_lines(_report(FileKind.CHECKPOINT, "c", checkpoint=detail)) == []


def test_a_lora_shows_format_rank_scale_and_flags() -> None:
    assert describe(_lora()) == "kohya, rank 4, scale 0.5"
    full = _lora(
        rank_min=2,
        rank_max=8,
        scale_min=0.25,
        scale_max=1.0,
        has_adaln=True,
        text_encoder_modules=5,
        has_extra_modules=True,
    )
    assert describe(full) == "kohya, rank 2-8, scale 0.25-1, adaLN, extra, TE"


def test_failures_show_the_error_type_and_other_kinds_nothing() -> None:
    assert describe(_report(error_type="LoraKeyMismatch", message="m")) == "LoraKeyMismatch"
    assert describe(_report(FileKind.TEXT_ENCODER, "text-encoder-qwen3-0.6b")) == ""
    assert describe(_report(FileKind.NOT_ANIMA, "not-anima")) == ""


# --- report_lines and warnings -----------------------------------------------------------


def test_lines_are_aligned_in_columns_and_end_with_the_path() -> None:
    ckpt = CheckpointDetail(28, "anima-2b", None, "net.", ("BF16",))
    lines = report_lines(
        [
            _report(FileKind.CHECKPOINT, "checkpoint-28", name="a.safetensors", checkpoint=ckpt),
            _lora(),
        ]
    )
    assert len(lines) == 2
    assert lines[0].startswith("checkpoint-28  ")
    assert lines[0].endswith("/models/a.safetensors")
    # the path starts at the same column on every line
    assert lines[0].index("/models") == lines[1].index("/models")
    assert "1.0 KB" in lines[0]


def test_a_failure_gets_its_message_on_an_indented_line() -> None:
    report = _report(error_type="LoraKeyMismatch", message="not for Anima.\nUse another one")
    lines = report_lines([report])
    assert len(lines) == 2
    assert lines[1] == "    not for Anima.\\x0aUse another one"


def test_a_ready_kind_has_no_message_line() -> None:
    assert len(report_lines([_lora()])) == 1


def test_control_characters_in_a_path_are_escaped() -> None:
    lines = report_lines([_report(name="evil\x1b[31m\nname.safetensors")])
    assert len(lines) == 1
    assert "\x1b" not in lines[0] and "\n" not in lines[0]
    assert "evil\\x1b[31m\\x0aname.safetensors" in lines[0]


def test_no_reports_no_lines() -> None:
    assert report_lines([]) == []


def test_a_disagreeing_metadata_alpha_warns_with_both_values() -> None:
    warnings = warning_lines(_lora(metadata_alpha=16.0, metadata_alpha_disagrees=True))
    assert len(warnings) == 1
    text = warnings[0]
    assert text.startswith("    warning: ")
    assert "16" in text and "0.5" in text
    assert "ComfyUI" in text and "Krita" in text


def test_a_scale_range_is_shown_in_the_disagreement_warning() -> None:
    lora = _lora(metadata_alpha=16.0, metadata_alpha_disagrees=True, scale_min=0.25, scale_max=1.0)
    assert "0.25-1" in warning_lines(lora)[0]


def test_an_unreadable_metadata_alpha_warns() -> None:
    warnings = warning_lines(_lora(metadata_alpha_unreadable=True))
    assert len(warnings) == 1 and "could not be read" in warnings[0]


def test_no_warning_for_clean_loras_and_other_files() -> None:
    assert warning_lines(_lora()) == []
    assert warning_lines(_report()) == []


def test_warnings_follow_their_file_line() -> None:
    lines = report_lines([_lora(metadata_alpha=16.0, metadata_alpha_disagrees=True), _lora()])
    assert len(lines) == 3 and lines[1].startswith("    warning:")


# --- format_summary ----------------------------------------------------------------------


def test_summary_counts_groups_and_kinds_with_sizes() -> None:
    result = _result(
        _lora(),
        _lora(),
        _report(FileKind.CHECKPOINT, "checkpoint-28", size=2_000_000_000),
        _report(),
    )
    text = "\n".join(format_summary(result, None))
    assert "4 files inspected" in text
    assert "kohya" in text and "checkpoint-28" in text and "not-anima" in text
    group_lines = [ln for ln in format_summary(result, None) if ln.startswith("  ")]
    assert any(ln.split() == ["checkpoint-28", "1"] for ln in group_lines)
    assert any(ln.split() == ["kohya", "2"] for ln in group_lines)
    assert any(ln.split()[:2] == ["checkpoint", "1"] and "2.0 GB" in ln for ln in group_lines)
    assert any(ln.split()[:2] == ["lora", "2"] and "2.0 KB" in ln for ln in group_lines)
    assert "Skipped" not in text and "Ignored" not in text and "CSV" not in text


def test_summary_of_one_file_and_of_none() -> None:
    assert "1 file inspected" in "\n".join(format_summary(_result(_lora()), None))
    assert "Summary: no .safetensors files were found" in "\n".join(format_summary(_result(), None))


def test_summary_mentions_skips_ignored_files_unreadable_folders_and_csv() -> None:
    result = _result(
        _lora(),
        skipped_links=(Path("/a/link"), Path("/a/other")),
        ignored=(Path("/a/old.ckpt"),),
        unreadable_folders=(Path("/a/secret\x1b[2J"),),
    )
    text = "\n".join(format_summary(result, Path("/out/census.csv")))
    assert "Skipped links: 2" in text
    assert "Ignored pickle files: 1" in text and "never opened" in text
    assert "Folders that could not be read: 1" in text
    assert "/a/secret\\x1b[2J" in text and "\x1b" not in text
    assert "CSV written: /out/census.csv" in text


def test_the_csv_path_is_escaped() -> None:
    text = "\n".join(format_summary(_result(), Path("/out/x\ny.csv")))
    assert "x\\x0ay.csv" in text


def test_only_reports_with_a_message_get_a_message_line() -> None:
    lines = report_lines([_report(FileKind.TEXT_ENCODER, "te"), _lora()])
    assert len(lines) == 2
    problem = _report(FileKind.CHECKPOINT_REJECTED, "checkpoint-rejected", message="why\nnot")
    assert report_lines([problem])[1] == "    why\\x0anot"


def _turbo_lora(name: str) -> FileReport:
    detail = LoraDetail(**LORA.__dict__)
    return _report(FileKind.LORA, "kohya", name=name, lora=detail)


def test_a_lora_named_turbo_gets_a_probable_note_that_a_renamed_one_escapes() -> None:
    (note,) = warning_lines(_turbo_lora("Anima-Turbo-lora.safetensors"))
    assert note.startswith("    note: ")
    for text in ("looks like a Turbo LoRA", "file name", "probable", "renamed", "to verify"):
        assert text in note
    assert "certain" not in note.replace("not certain", "")


def test_the_turbo_note_is_only_for_a_lora_named_turbo_and_only_the_name_counts() -> None:
    assert warning_lines(_turbo_lora("character.safetensors")) == []
    folder_named = _report(FileKind.LORA, "kohya", lora=LoraDetail(**LORA.__dict__))
    assert warning_lines(folder_named) == []
    checkpoint = _report(FileKind.NOT_ANIMA, name="turbo.safetensors")
    assert warning_lines(checkpoint) == []


def test_the_inspect_note_shares_its_wording_with_the_finding() -> None:
    from anima_merger.core.turbo_sign import LORA_LIMIT, LORA_NATURE

    (note,) = warning_lines(_turbo_lora("turbo.safetensors"))
    assert LORA_NATURE in note and LORA_LIMIT in note
