"""The `--heatmap` option itself: argparse only, so the parsers can import it without a cycle
(the printing of the maps is in `cli_heatmap`)."""

import argparse

HEATMAP_HELP = (
    "also draw the result as a heat map per block: colours on a terminal that has them, with "
    "the character of each level on top; the characters ▁▂▃▄▅▆▇█ alone when the output is "
    "piped or written to a file, with --events, or with NO_COLOR set; wraps to the width of the "
    "terminal. The numbers are certo (measured on the weights); what they say about the images "
    "is not known"
)


def add_heatmap_option(parser: argparse.ArgumentParser) -> None:
    """Add `--heatmap` to the parser of a command."""
    parser.add_argument("--heatmap", action="store_true", help=HEATMAP_HELP)
