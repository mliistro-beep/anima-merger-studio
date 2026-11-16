"""The lines of `explore` and the commands of its cells."""

import shlex
from pathlib import Path

import pytest

from anima_merger.cli_explore_format import command_lines, saved_name
from anima_merger.cli_ready_command import UNUSUAL_NAME_NOTE
from anima_merger.preview.explore_cells import explore_cells
from anima_merger.preview.request import generation_request

A = Path("/m/a.safetensors")
B = Path("/m/b b.safetensors")


def cells(*seeds: int):  # type: ignore[no-untyped-def]
    request = generation_request(
        {
            "checkpoint": A,
            "blocks": 28,
            "prompt": "p",
            "merge": {"sources": (A, B), "method": "weighted_sum", "low": 0.0, "high": 1.0},
        }
    )
    return explore_cells(request, seeds)[1]


def test_the_saved_file_is_named_after_the_weight_seed() -> None:
    assert saved_name(12) == "explore_wseed_12.safetensors"


FOLDER = Path("/o/my run")


def test_each_cell_has_a_comment_with_its_image_and_the_command_that_saves_it() -> None:
    lines = command_lines(cells(5, 6), FOLDER)

    assert lines[0] == "# cell_01.png (wseed 5)" and lines[2] == "# cell_02.png (wseed 6)"
    assert lines[1].startswith("anima-merger merge /m/a.safetensors '/m/b b.safetensors' ")
    assert lines[1].endswith(
        "--random-seed 5 --low 0.0 --high 1.0 --out '/o/my run/explore_wseed_5.safetensors'"
    )


def test_a_command_that_cannot_be_shown_ready_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anima_merger.cli_explore_format.ready_merge_command", lambda *a, **k: None)

    assert command_lines(cells(5), FOLDER) == [
        "# cell_01.png (wseed 5)",
        f"# no ready command: {UNUSUAL_NAME_NOTE}",
    ]


def test_the_sources_and_the_output_are_absolute_paths() -> None:
    request = generation_request(
        {
            "checkpoint": A,
            "blocks": 28,
            "prompt": "p",
            "merge": {"sources": (A, B), "method": "weighted_sum"},
        }
    )
    link = Path("/m/../m/a.safetensors")
    use = request.merge
    assert use is not None
    relative = request.model_copy(update={"merge": use.model_copy(update={"sources": (link, B)})})
    cell = explore_cells(relative, (3,))[1]

    line = command_lines(cell, Path("rel/folder"))[1]

    words = shlex.split(line)
    assert words[2:4] == [str(Path("/m/a.safetensors")), str(B)]
    assert Path(words[words.index("--out") + 1]) == Path("rel/folder").resolve() / saved_name(3)


def test_a_folder_with_unusual_characters_gives_no_ready_command() -> None:
    lines = command_lines(cells(5), Path("/o/bad\x1b[31mname"))

    assert lines == ["# cell_01.png (wseed 5)", f"# no ready command: {UNUSUAL_NAME_NOTE}"]
