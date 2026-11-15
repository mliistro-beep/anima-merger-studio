"""The name of a generated image: safe, with the seed and the time, never one that is taken."""

from datetime import datetime
from pathlib import Path

import pytest

from anima_merger.preview.output_name import (
    MAX_STEM_CHARS,
    ImageNameError,
    free_image_path,
    image_file_name,
    safe_stem,
)

NOW = datetime(2026, 11, 15, 9, 5, 3)


def test_the_name_has_the_model_the_seed_and_the_time() -> None:
    assert image_file_name("anima-2b", 42, NOW) == "anima-2b_s42_20261115-090503.png"


@pytest.mark.parametrize(
    ("stem", "safe"),
    [
        ("my model v2", "my_model_v2"),
        ("a/b\\c:d*e", "a_b_c_d_e"),
        ("--dash", "dash"),
        (".hidden", "hidden"),
        ("tab\there\nnew", "tab_here_new"),
        ("bidi‮evil​zero", "bidi_evil_zero"),
        ("caffè-日本", "caffè-日本"),
        ("bad\udcffbyte", "bad_byte"),
        ("", "image"),
        ("...", "image"),
    ],
)
def test_the_model_stem_is_made_safe_for_a_file_name(stem: str, safe: str) -> None:
    assert safe_stem(stem) == safe


def test_a_very_long_stem_is_cut() -> None:
    assert len(safe_stem("x" * 500)) == MAX_STEM_CHARS


def test_a_free_name_is_used_as_it_is(tmp_path: Path) -> None:
    assert free_image_path(tmp_path, "a.png") == tmp_path / "a.png"


def test_a_name_that_exists_gets_a_number(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"x")
    assert free_image_path(tmp_path, "a.png") == tmp_path / "a-2.png"
    (tmp_path / "a-2.png").write_bytes(b"x")
    assert free_image_path(tmp_path, "a.png") == tmp_path / "a-3.png"


def test_an_unfinished_file_with_the_name_counts_as_taken(tmp_path: Path) -> None:
    (tmp_path / "a.png.partial").write_bytes(b"x")
    assert free_image_path(tmp_path, "a.png") == tmp_path / "a-2.png"


def test_a_dangling_link_counts_as_taken(tmp_path: Path) -> None:
    (tmp_path / "a.png").symlink_to(tmp_path / "nothing")
    assert free_image_path(tmp_path, "a.png") == tmp_path / "a-2.png"


def test_a_folder_that_does_not_exist_yet_has_free_names(tmp_path: Path) -> None:
    assert free_image_path(tmp_path / "new", "a.png") == tmp_path / "new" / "a.png"


def test_too_many_images_with_the_same_name_is_an_error_with_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anima_merger.preview.output_name.MAX_SAME_NAME", 3)
    for name in ("a.png", "a-2.png", "a-3.png"):
        (tmp_path / name).write_bytes(b"x")

    with pytest.raises(ImageNameError, match="--out"):
        free_image_path(tmp_path, "a.png")
