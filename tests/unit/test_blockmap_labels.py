"""The labels file: one row per folder (path,type,note), validated, hashed, matched to files."""

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from anima_merger.core.blockmap import BlockMapError
from anima_merger.core.blockmap.labels import (
    LABEL_TYPES,
    MAX_LABEL_ROWS,
    MAX_LABELS_BYTES,
    LabelRow,
    LabelsError,
    LabelUsage,
    LoraLabels,
    label_for,
    label_usage,
    read_labels,
)

HEADER = "path,type,note\n"


def write(tmp_path: Path, text: str | bytes, name: str = "labels.csv") -> Path:
    path = tmp_path / name
    if isinstance(text, str):
        text = text.encode("utf-8")
    path.write_bytes(text)
    return path


def test_the_five_types_are_known() -> None:
    assert LABEL_TYPES == ("character", "style", "concept", "detail", "other")


def test_a_valid_file_is_read_with_its_hash(tmp_path: Path) -> None:
    raw = HEADER + "/a/b,style,artist\n/a/c,character,\n/a/d/e,detail,  spaced  \n"
    path = write(tmp_path, raw)
    labels = read_labels(path)
    assert [(r.path, r.type, r.note) for r in labels.rows] == [
        (Path("/a/b"), "style", "artist"),
        (Path("/a/c"), "character", ""),
        (Path("/a/d/e"), "detail", "spaced"),
    ]
    assert labels.sha256 == hashlib.sha256(raw.encode()).hexdigest()
    assert labels.source == path


def test_bom_crlf_blank_lines_and_quoted_cells_are_tolerated(tmp_path: Path) -> None:
    raw = '﻿path,type,note\r\n\r\n"/a/b, c",style,"x, y"\r\n'
    labels = read_labels(write(tmp_path, raw))
    assert labels.rows[0].path == Path("/a/b, c") and labels.rows[0].note == "x, y"


def test_the_hash_covers_the_bytes_of_the_file_bom_included(tmp_path: Path) -> None:
    raw = "﻿" + HEADER
    assert read_labels(write(tmp_path, raw)).sha256 == hashlib.sha256(raw.encode()).hexdigest()


def test_a_header_only_file_is_an_empty_collection(tmp_path: Path) -> None:
    assert read_labels(write(tmp_path, HEADER)).rows == ()


def test_paths_are_normalised_without_resolving_links(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    labels = read_labels(write(tmp_path, f"{HEADER}{tmp_path}/link/./x/../y,other,\n"))
    assert labels.rows[0].path == tmp_path / "link" / "y"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "header"),
        ("path,type\n", "header"),
        ("type,path,note\n", "header"),
        ("Path,type,note\n", "header"),
        (HEADER + "/a,style\n", "line 2.*columns instead of 3"),
        (HEADER + "/a,style,x,y\n", "line 2.*columns instead of 3"),
        (HEADER + "rel/dir,style,\n", r"line 2.*absolute"),
        (HEADER + ",style,\n", r"line 2.*absolute"),
        (HEADER + "/a,Style,\n", r"line 2.*'Style'.*character, style, concept, detail, other"),
        (HEADER + "/a,,\n", r"line 2.*allowed"),
        (HEADER + "/a,style,x\n/b,painting,\n", r"line 3.*painting"),
        (HEADER + "/a,style,x\n/a/,character,\n", r"line 3.*line 2"),
        (HEADER + "/a,style,x\n/a/../a,style,\n", r"line 3.*already"),
        (HEADER + "/a,style," + "n" * 201 + "\n", r"line 2.*note.*too long"),
        (HEADER + "/a,style,bad\x07note\n", r"line 2.*note.*control"),
        (HEADER + "/a\x00b,style,\n", r"line 2.*path"),
        (HEADER + '/a,style,"two\nlines"\n', r"line 3.*note.*control"),
    ],
)
def test_every_error_names_the_line_and_what_to_do(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(LabelsError, match=match) as info:
        read_labels(write(tmp_path, text))
    assert isinstance(info.value, BlockMapError)
    assert "labels.csv" in str(info.value)


def test_a_pydantic_error_never_leaks(tmp_path: Path) -> None:
    for text in (HEADER + "/a,nope,\n", HEADER + "rel,style,\n"):
        with pytest.raises(LabelsError):
            read_labels(write(tmp_path, text))


def test_a_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LabelsError, match="UTF-8"):
        read_labels(write(tmp_path, HEADER.encode() + b"/a\xff,style,\n"))


def test_a_file_over_the_size_limit_is_refused_without_being_parsed(tmp_path: Path) -> None:
    big = HEADER + "/a,style," + "x" * MAX_LABELS_BYTES + "\n"
    with pytest.raises(LabelsError, match="too large"):
        read_labels(write(tmp_path, big))


def test_too_many_rows_are_refused(tmp_path: Path) -> None:
    rows = "".join(f"/f{i},other,\n" for i in range(MAX_LABEL_ROWS + 1))
    with pytest.raises(LabelsError, match="too many"):
        read_labels(write(tmp_path, HEADER + rows))
    ok = "".join(f"/f{i},other,\n" for i in range(MAX_LABEL_ROWS))
    assert len(read_labels(write(tmp_path, HEADER + ok, "ok.csv")).rows) == MAX_LABEL_ROWS


@pytest.mark.parametrize("kind", ["missing", "folder"])
def test_a_file_that_cannot_be_read_is_a_typed_error(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "nope.csv"
    if kind == "folder":
        path.mkdir()
    with pytest.raises(LabelsError, match="could not be read"):
        read_labels(path)


def test_a_csv_syntax_error_is_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(LabelsError, match="line 2"):
        read_labels(write(tmp_path, HEADER + '/a,style,"unterminated\n'))


def test_rows_are_immutable_and_validated_directly() -> None:
    row = LabelRow(path=Path("/a"), type="style", note="x")
    with pytest.raises(ValidationError):
        row.note = "y"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        LabelRow(path=Path("rel"), type="style")
    with pytest.raises(ValidationError):
        LabelRow(path=Path("/a"), type="nope")
    with pytest.raises(ValidationError):
        LabelRow(path=Path("/a"), type="style", extra=1)  # type: ignore[call-arg]


def labels_of(*rows: tuple[str, str]) -> LoraLabels:
    return LoraLabels(
        rows=tuple(LabelRow(path=Path(p), type=t) for p, t in rows),
        sha256="0" * 64,
        source=Path("/l.csv"),
    )


def test_the_closest_ancestor_wins() -> None:
    labels = labels_of(
        ("/loras", "other"), ("/loras/styles", "style"), ("/loras/styles/x", "detail")
    )
    assert label_for(labels, Path("/loras/styles/x/a.safetensors")) == labels.rows[2]
    assert label_for(labels, Path("/loras/styles/y/a.safetensors")) == labels.rows[1]
    assert label_for(labels, Path("/loras/a.safetensors")) == labels.rows[0]
    assert label_for(labels, Path("/loras/styles/x/deep/er/a.safetensors")) == labels.rows[2]


def test_no_ancestor_means_no_label() -> None:
    labels = labels_of(("/loras/a", "style"))
    assert label_for(labels, Path("/loras/ab/x.safetensors")) is None  # prefix, not ancestor
    assert label_for(labels, Path("/other/x.safetensors")) is None
    assert label_for(labels_of(), Path("/loras/a/x.safetensors")) is None


def test_the_file_itself_is_not_a_folder_row() -> None:
    labels = labels_of(("/loras/a/x.safetensors", "style"))
    assert label_for(labels, Path("/loras/a/x.safetensors")) is None


def test_links_are_not_resolved(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    labels = labels_of((str(real), "style"))
    assert label_for(labels, tmp_path / "link" / "a.safetensors") is None
    assert label_for(labels, real / "a.safetensors") == labels.rows[0]


def test_a_relative_lora_path_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    labels = labels_of((str(tmp_path), "other"))
    assert label_for(labels, Path("a.safetensors")) == labels.rows[0]


def test_a_path_that_is_not_text_is_refused() -> None:
    with pytest.raises(ValidationError, match="text"):
        LabelRow(path=5, type="style")


# --- which rows and files the labels reached ----------------------------------------------


def test_usage_counts_labeled_and_unlabeled_files_and_lists_unused_rows() -> None:
    labels = labels_of(("/loras/a", "style"), ("/gone", "other"), ("/loras/b", "detail"))
    paths = [
        Path("/loras/a/1.safetensors"),
        Path("/loras/a/deep/2.safetensors"),
        Path("/elsewhere/3.safetensors"),
    ]
    usage = label_usage(labels, paths)
    assert usage == LabelUsage(2, 1, (Path("/gone"), Path("/loras/b")))


def test_a_row_shadowed_by_a_closer_row_is_unused_when_it_labels_no_file() -> None:
    labels = labels_of(("/loras", "other"), ("/loras/a", "style"))
    usage = label_usage(labels, [Path("/loras/a/1.safetensors")])
    assert usage.unused_rows == (Path("/loras"),)


def test_usage_of_nothing_and_of_no_rows() -> None:
    assert label_usage(labels_of(("/x", "style")), []) == LabelUsage(0, 0, (Path("/x"),))
    assert label_usage(labels_of(), [Path("/a/b.safetensors")]) == LabelUsage(0, 1, ())


def test_usage_is_immutable() -> None:
    with pytest.raises(AttributeError):
        label_usage(labels_of(), []).labeled_files = 3  # type: ignore[misc]


# --- characters that must not be in a path or a note --------------------------------------


@pytest.mark.parametrize("char", ["\u200b", "\u202e", "\u2028", "\u2029", "\U000e0041"])
def test_format_and_separator_characters_are_refused_like_controls(
    tmp_path: Path, char: str
) -> None:
    with pytest.raises(LabelsError, match="line 2.*invisible characters"):
        read_labels(write(tmp_path, f"{HEADER}/loras,style,bad{char}note\n"))
    with pytest.raises(LabelsError, match="line 2.*invisible characters"):
        read_labels(write(tmp_path, f"{HEADER}/loras/a{char}b,style,\n"))


def test_accents_and_japanese_text_are_still_accepted(tmp_path: Path) -> None:
    labels = read_labels(write(tmp_path, f"{HEADER}/loras/caf\u00e9,style,\u30e2\u30c7\u30eb\n"))
    assert labels.rows[0].note == "\u30e2\u30c7\u30eb"
