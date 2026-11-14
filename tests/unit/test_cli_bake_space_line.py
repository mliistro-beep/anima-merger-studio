"""The disk space line of `bake`: the verb agrees with what needs the space."""

from pathlib import Path

from anima_merger.cli_bake_format import space_line


def test_one_thing_needs_the_space() -> None:
    line = space_line(2000, 5000, Path("/x"), ["the result"])

    assert line == "Disk space: the result needs about 2.0 KB; 5.0 KB free in /x"


def test_several_things_need_the_space() -> None:
    line = space_line(2000, 5000, Path("/x"), ["the result", "the text encoder files"])

    assert line == (
        "Disk space: the result and the text encoder files need about 2.0 KB; 5.0 KB free in /x"
    )


def test_text_encoder_files_alone_need_the_space() -> None:
    line = space_line(2000, 5000, Path("/x"), ["the text encoder files"])

    assert line == "Disk space: the text encoder files need about 2.0 KB; 5.0 KB free in /x"
