"""The terminal rendering of a heat map: characters, ANSI colours, wrapping, NO_COLOR."""

import os
import re
import shutil

import pytest

from anima_merger.heatmap import (
    DIVERGING,
    LEVELS,
    SEQUENTIAL,
    ColorMode,
    Heatmap,
    HeatRow,
    Mode,
    Reading,
    detect_color_mode,
    render,
    terminal_width,
)
from anima_merger.heatmap.palette import DIVERGING_256, SEQUENTIAL_256, luminance
from tests.unit.heatmap_helpers import comparison, single

ANSI = re.compile(r"\x1b\[[0-9;]*m")
BARS = "▁▂▃▄▅▆▇█"
RAMP = tuple(float(n) for n in range(LEVELS))  # one value per level, 0..7


def text(heatmap: Heatmap, **options: object) -> str:
    return "\n".join(render(heatmap, **options))  # type: ignore[arg-type]


# --- colour mode --------------------------------------------------------------------------


def test_no_color_turns_colours_off_even_on_a_truecolor_terminal() -> None:
    env = {"NO_COLOR": "1", "COLORTERM": "truecolor", "TERM": "xterm-256color"}
    assert detect_color_mode(env, is_tty=True) is ColorMode.NONE


def test_an_empty_no_color_does_not_count() -> None:
    env = {"NO_COLOR": "", "COLORTERM": "truecolor"}
    assert detect_color_mode(env, is_tty=True) is ColorMode.TRUECOLOR


def test_output_that_is_not_a_terminal_has_no_colours() -> None:
    assert detect_color_mode({"COLORTERM": "truecolor"}, is_tty=False) is ColorMode.NONE


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"COLORTERM": "truecolor"}, ColorMode.TRUECOLOR),
        ({"COLORTERM": "24bit", "TERM": "xterm"}, ColorMode.TRUECOLOR),
        ({"TERM": "xterm-256color"}, ColorMode.ANSI256),
        ({"TERM": "screen-256color"}, ColorMode.ANSI256),
        ({"TERM": "xterm"}, ColorMode.NONE),
        ({"TERM": "dumb", "COLORTERM": "truecolor"}, ColorMode.NONE),
        ({}, ColorMode.NONE),
    ],
)
def test_the_color_mode_follows_the_terminal_capabilities(
    env: dict[str, str], expected: ColorMode
) -> None:
    assert detect_color_mode(env, is_tty=True) is expected


def test_the_terminal_width_comes_from_columns_or_defaults_to_80() -> None:
    assert terminal_width({"COLUMNS": "132"}) == 132
    assert terminal_width({}) >= 20


@pytest.mark.parametrize("columns", ["abc", "", "-5", "0", "1.5"])
def test_a_columns_that_is_not_a_positive_number_falls_back_to_the_terminal_size(
    columns: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback: os.terminal_size((100, 24)))
    assert terminal_width({"COLUMNS": columns}) == 100


def test_a_tiny_terminal_width_is_raised_to_a_usable_one() -> None:
    assert terminal_width({"COLUMNS": "3"}) == 20


# --- palettes -----------------------------------------------------------------------------


def test_the_sequential_palette_gets_lighter_at_every_step_so_it_reads_without_hue() -> None:
    assert len(SEQUENTIAL) == LEVELS
    lights = [luminance(rgb) for rgb in SEQUENTIAL]
    assert lights == sorted(lights) and len(set(lights)) == LEVELS


def test_the_diverging_palette_is_blue_one_way_orange_the_other_and_light_in_the_middle() -> None:
    assert len(DIVERGING) == 9
    middle = DIVERGING[4]
    assert luminance(middle) == max(luminance(c) for c in DIVERGING)
    for r, _, b in DIVERGING[:4]:
        assert b > r  # more in B: blue
    for r, _, b in DIVERGING[5:]:
        assert r > b  # more in A: orange
    assert len(set(DIVERGING)) == 9


_CUBE = (0, 95, 135, 175, 215, 255)


def _xterm_rgb(index: int) -> tuple[int, int, int]:
    """The colour of an index of the cube of the 256-colour palette (16 to 231)."""
    cube = index - 16
    return _CUBE[cube // 36], _CUBE[cube // 6 % 6], _CUBE[cube % 6]


def test_the_256_colour_tables_have_one_distinct_index_per_level() -> None:
    assert len(SEQUENTIAL_256) == LEVELS and len(set(SEQUENTIAL_256)) == LEVELS
    assert len(DIVERGING_256) == len(DIVERGING) and len(set(DIVERGING_256)) == len(DIVERGING)
    assert all(16 <= index <= 231 for index in (*SEQUENTIAL_256, *DIVERGING_256))


def test_the_256_colour_sequential_ramp_gets_lighter_at_every_step() -> None:
    lights = [luminance(_xterm_rgb(index)) for index in SEQUENTIAL_256]
    assert lights == sorted(lights) and len(set(lights)) == LEVELS


def test_the_256_colour_diverging_ramp_is_blue_orange_and_lightest_in_the_middle() -> None:
    colours = [_xterm_rgb(index) for index in DIVERGING_256]
    assert luminance(colours[4]) == max(luminance(c) for c in colours)
    assert all(b > r for r, _, b in colours[:4]) and all(r > b for r, _, b in colours[5:])


# --- the character fallback ---------------------------------------------------------------


def test_the_plain_text_shows_the_level_with_the_eight_bars() -> None:
    lines = render(single(("all", RAMP)), width=80, color=ColorMode.NONE)
    row = next(line for line in lines if line.startswith("all"))
    for level, bar in enumerate(BARS):
        assert bar * 2 in row, level
    assert row.index("▁") < row.index("█")
    assert not ANSI.search("\n".join(lines))


def test_there_is_a_title_a_block_number_line_a_legend_and_the_reliability() -> None:
    lines = render(single(("all", RAMP)), width=80, color=ColorMode.NONE)
    assert lines[0] == "Energy per block (% of the energy)"
    header = next(line for line in lines if line.startswith("block"))
    assert header.split() == ["block", *[str(n) for n in range(LEVELS)]]
    scale = next(line for line in lines if line.startswith("Scale"))
    assert BARS in scale
    legend = " ".join(" ".join(lines).split())
    assert "0 to the largest value, 7 (% of the energy)" in legend
    assert any(line.startswith("Reliability of the numbers: certo") for line in lines)


def test_a_reading_is_shown_with_its_own_weaker_label() -> None:
    heatmap = single(
        ("all", RAMP), reading=Reading("where the update is, not what it does", "probabile")
    )
    lines = render(heatmap, width=80, color=ColorMode.NONE)
    reading = next(line for line in lines if line.startswith("Reading"))
    assert "not what it does" in reading and "probabile" in reading


def test_notes_are_printed_after_the_legend() -> None:
    lines = render(single(("all", RAMP), notes=("1 value was not finite.",)), width=80)
    assert "Note: 1 value was not finite." in lines


def test_rows_are_in_the_order_given_and_aligned() -> None:
    heatmap = single(("self_attn", (1.0, 2.0)), ("mlp", (3.0, 4.0)))
    lines = render(heatmap, width=80, color=ColorMode.NONE)
    names = [line for line in lines if line.startswith(("self_attn", "mlp"))]
    assert [line.split()[0] for line in names] == ["self_attn", "mlp"]
    assert len({line.index(" ") for line in names if line.startswith("self_attn")}) == 1
    assert names[1].startswith("mlp      ")  # padded to the longest part name


def test_a_missing_block_is_a_dot_and_the_legend_explains_it() -> None:
    lines = render(single(("all", (None, 1.0))), width=80, color=ColorMode.NONE)
    row = next(line for line in lines if line.startswith("all"))
    assert "··" in row
    assert any("no data" in line for line in lines)


def test_no_dot_legend_when_every_block_has_data() -> None:
    assert not any("no data" in line for line in render(single(("all", (1.0, 2.0))), width=80))


def test_all_zero_data_says_so_in_words() -> None:
    lines = render(single(("all", (0.0, 0.0))), width=80)
    assert any("all the values are 0" in line.lower() for line in lines)


def test_a_map_with_no_value_says_so_and_draws_no_scale() -> None:
    lines = render(single(("all", (None, None))), width=80)
    assert any("no value" in line.lower() for line in lines)
    assert not any(line.startswith("Scale") for line in lines)


def test_the_comparison_fallback_names_the_side_in_every_cell() -> None:
    lines = render(comparison((-8.0, -2.0, 0.0, 2.0, 8.0)), width=80, color=ColorMode.NONE)
    row = next(line for line in lines if line.startswith("all"))
    assert row.split()[1:] == ["B█", "B▂", "==", "A▂", "A█"]
    legend = " ".join(" ".join(lines).split())
    assert "more in LoRA 2" in legend and "more in LoRA 1" in legend
    assert "B = more in LoRA 2 (down to -8)" in legend and "A = more in LoRA 1 (up to 8)" in legend
    assert any(line.startswith("Scale: B█ B▆ B▄ B▂ == A▂ A▄ A▆ A█") for line in lines)


# --- colours ------------------------------------------------------------------------------


def test_truecolor_paints_every_cell_with_the_palette_and_resets() -> None:
    lines = render(single(("all", RAMP)), width=80, color=ColorMode.TRUECOLOR)
    row = next(line for line in lines if line.startswith("all"))
    for r, g, b in SEQUENTIAL:
        assert f"\x1b[48;2;{r};{g};{b}m" in row
    assert row.count("\x1b[0m") == LEVELS


def test_ansi256_uses_the_indexed_colours() -> None:
    row = next(
        line
        for line in render(single(("all", RAMP)), width=80, color=ColorMode.ANSI256)
        if line.startswith("all")
    )
    assert "\x1b[48;5;" in row and "48;2;" not in row
    for index in SEQUENTIAL_256:
        assert f"\x1b[48;5;{index}m" in row
    assert row.count("\x1b[0m") == LEVELS


def test_a_coloured_map_has_the_same_columns_as_the_plain_one() -> None:
    heatmap = single(("self_attn", RAMP), ("mlp", RAMP[::-1]))
    plain = render(heatmap, width=80, color=ColorMode.NONE)
    coloured = [ANSI.sub("", line) for line in render(heatmap, width=80, color=ColorMode.TRUECOLOR)]
    assert [len(line) for line in coloured[:3]] == [len(line) for line in plain[:3]]


def test_the_colour_legend_has_one_swatch_per_level() -> None:
    lines = render(single(("all", RAMP)), width=80, color=ColorMode.TRUECOLOR)
    scale = next(line for line in lines if line.startswith("Scale"))
    assert scale.count("\x1b[0m") == LEVELS


def test_the_comparison_colours_use_the_diverging_palette_and_the_legend_names_them() -> None:
    lines = render(comparison((-8.0, 0.0, 8.0)), width=80, color=ColorMode.TRUECOLOR)
    assert "blue = more in LoRA 2 (down to -8)" in " ".join(" ".join(lines).split())
    assert "orange = more in LoRA 1 (up to 8)" in " ".join(" ".join(lines).split())
    row = next(line for line in lines if line.startswith("all"))
    for r, g, b in (DIVERGING[0], DIVERGING[4], DIVERGING[8]):
        assert f"\x1b[48;2;{r};{g};{b}m" in row


def test_a_missing_block_has_no_colour() -> None:
    row = next(
        line
        for line in render(single(("all", (None, 1.0))), width=80, color=ColorMode.TRUECOLOR)
        if line.startswith("all")
    )
    assert "··" in ANSI.sub("", row)


# --- width --------------------------------------------------------------------------------


@pytest.mark.parametrize("blocks", [28, 40, 52])
@pytest.mark.parametrize("width", [60, 80, 120])
def test_the_map_wraps_to_the_terminal_width_and_keeps_every_block(blocks: int, width: int) -> None:
    heatmap = single(
        ("self_attn", tuple(float(n) for n in range(blocks))), ("mlp", (1.0,) * blocks)
    )
    lines = render(heatmap, width=width, color=ColorMode.NONE)
    assert all(len(line) <= width for line in lines)
    headers = [line.split()[1:] for line in lines if line.startswith("block")]
    assert [int(n) for header in headers for n in header] == list(range(blocks))
    assert len(headers) > 1 or width >= 120
    cells = [len(line.split()) - 1 for line in lines if line.startswith("mlp")]
    assert sum(cells) == blocks


def test_a_very_narrow_width_still_draws_one_block_per_line_group() -> None:
    lines = render(single(("all", (1.0, 2.0, 3.0))), width=1, color=ColorMode.NONE)
    assert len([line for line in lines if line.startswith("block")]) == 3


def test_a_map_that_fits_is_not_split() -> None:
    lines = render(single(("all", RAMP)), width=200, color=ColorMode.NONE)
    assert len([line for line in lines if line.startswith("block")]) == 1


def test_three_digit_block_numbers_get_wider_cells() -> None:
    lines = render(single(("all", tuple(float(n) for n in range(101)))), width=1000)
    header = next(line for line in lines if line.startswith("block"))
    assert header.split()[-1] == "100"


# --- safety -------------------------------------------------------------------------------


def test_control_characters_in_the_text_never_reach_the_terminal() -> None:
    heatmap = Heatmap(
        title="evil \x1b[31m title\n",
        unit="u\x07",
        mode=Mode.SINGLE,
        blocks=1,
        rows=(HeatRow("p\x1b]0;x", (1.0,)),),
        reliability="certo",
        notes=("n\x1b[2J",),
        reading=Reading("r\r", "probabile"),
    )
    output = text(heatmap, width=80, color=ColorMode.NONE)
    assert "\x1b" not in output and "\x07" not in output and "\r" not in output
    assert "<U+001B>" in output


def test_accents_and_emoji_in_names_are_kept() -> None:
    heatmap = single(("blocchi è", (1.0,)), title="è \U0001f600")
    assert "è \U0001f600" in text(heatmap)


# --- the characters stay on the colours -----------------------------------------------------


def _cells_of(row: str) -> list[str]:
    return re.findall(r"\x1b\[48;[0-9;]+m(?:\x1b\[38;[0-9;]+m)?([^\x1b]*)\x1b\[0m", row)


@pytest.mark.parametrize("color", [ColorMode.TRUECOLOR, ColorMode.ANSI256])
def test_a_coloured_cell_carries_the_same_character_as_the_plain_map(color: ColorMode) -> None:
    heatmap = single(("all", RAMP))
    plain_row = next(line for line in render(heatmap, width=80) if line.startswith("all"))
    row = next(line for line in render(heatmap, width=80, color=color) if line.startswith("all"))
    assert _cells_of(row) == plain_row.split()[1:]
    assert "\x1b[38;" in row


@pytest.mark.parametrize("color", [ColorMode.TRUECOLOR, ColorMode.ANSI256])
def test_a_coloured_comparison_cell_carries_the_side_and_the_size(color: ColorMode) -> None:
    heatmap = comparison((-8.0, 0.0, 8.0))
    row = next(line for line in render(heatmap, width=80, color=color) if line.startswith("all"))
    assert _cells_of(row) == ["B█", "==", "A█"]


def test_the_character_is_dark_on_a_light_colour_and_light_on_a_dark_one() -> None:
    row = next(
        line
        for line in render(single(("all", RAMP)), width=80, color=ColorMode.TRUECOLOR)
        if line.startswith("all")
    )
    foregrounds = re.findall(r"\x1b\[38;2;(\d+);(\d+);(\d+)m", row)
    assert foregrounds[0] == ("255", "255", "255")  # darkest cell: white text
    assert foregrounds[-1] == ("0", "0", "0")  # lightest cell: black text


def test_ansi256_uses_black_or_white_text_from_the_palette() -> None:
    row = next(
        line
        for line in render(single(("all", RAMP)), width=80, color=ColorMode.ANSI256)
        if line.startswith("all")
    )
    assert "\x1b[38;5;231m" in row and "\x1b[38;5;16m" in row


def test_the_colour_legend_swatches_carry_characters_too() -> None:
    lines = render(comparison((-8.0, 8.0)), width=80, color=ColorMode.TRUECOLOR)
    scale = next(line for line in lines if line.startswith("Scale"))
    assert _cells_of(scale) == ["B█", "B▆", "B▄", "B▂", "==", "A▂", "A▄", "A▆", "A█"]


# --- the scale line ---------------------------------------------------------------------------


def test_the_open_scale_says_it_goes_from_zero_to_the_largest_value() -> None:
    lines = render(single(("all", (0.0, 3.0))), width=80)
    assert any("0 to the largest value, 3" in line for line in lines)
    assert not any("fixed scale" in line for line in lines)


def test_the_fixed_scale_says_so_and_names_its_range() -> None:
    lines = render(single(("all", (0.0, 0.05)), fixed_maximum=1.0), width=80)
    assert any("fixed scale 0 to 1" in line for line in lines)
    assert not any("largest value" in line for line in lines)


def test_the_single_scale_line_wraps_like_the_comparison_one() -> None:
    heatmap = single(("all", RAMP), unit="a very long unit " * 6)
    lines = render(heatmap, width=40)
    assert all(len(line) <= 40 for line in lines)
    start = next(n for n, line in enumerate(lines) if line.startswith("Scale"))
    assert lines[start + 1].startswith("  ") and "largest value" in lines[start + 1]


# --- long labels ------------------------------------------------------------------------------


def test_a_long_label_is_cut_to_a_third_of_the_width_with_an_ellipsis() -> None:
    heatmap = single(("a_really_long_part_name_indeed", (1.0, 2.0)), ("mlp", (1.0, 2.0)))
    lines = render(heatmap, width=60)
    rows = [line for line in lines if line.startswith(("a_really", "mlp"))]
    assert rows[0].split()[0] == "a_really_long_part_…"  # 60 // 3 = 20 characters
    assert all(len(line) <= 60 for line in rows)
    assert rows[1].index("█") == rows[0].index("█")


def test_a_short_label_is_not_touched() -> None:
    lines = render(single(("mlp", (1.0, 2.0))), width=60)
    assert any(line.startswith("mlp ") for line in lines)
    assert not any("…" in line for line in lines)


def test_a_label_cut_by_the_cap_leaves_room_for_the_blocks_at_a_narrow_width() -> None:
    heatmap = single(("x" * 80, tuple(float(n) for n in range(10))))
    lines = render(heatmap, width=30)
    assert all(len(line) <= 30 for line in lines)
    header = [line.split()[1:] for line in lines if line.startswith("block")]
    assert [int(n) for h in header for n in h] == list(range(10))
