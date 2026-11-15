"""The options of `generate`. Only argparse, the LoRA groups and the help are imported here, so
building the parser (and `--help`) stays instant and never loads torch or pydantic.

The defaults are those of the request (`preview/request.py`, which needs pydantic): an option left
out is not passed on, and the request fills it in. The limits are checked by the request when the
command runs, with messages that say what to use. A test compares the names and numbers written
here with the request.
"""

import argparse
from pathlib import Path

from anima_merger.cli_lora_groups import GENERATE_TEXTS, add_lora_options, lora_groups

SAMPLER_NAMES = ("er_sde", "euler")
IMAGE_SUFFIX = ".png"


def add_generate_options(parser: argparse.ArgumentParser) -> None:
    """The options of the command, `--lora` and `--strength` included."""
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        metavar="CKPT",
        help="the Anima checkpoint (.safetensors, only read); its block count is read from it",
    )
    parser.add_argument(
        "--prompt",
        required=True,
        metavar="TEXT",
        help="what to draw, up to 4000 characters; write --prompt=TEXT if it starts with a dash",
    )
    parser.add_argument(
        "--negative",
        metavar="TEXT",
        help="what to keep out of the image, up to 4000 characters (default none)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="FILE",
        help="the PNG to write; it must end in .png, must not exist (nothing is ever "
        "overwritten) and its folder must exist. Default: MODEL_sSEED_DATE-TIME.png in the "
        "folder of the images of the settings, else in the 'generated' folder of the data folder",
    )
    add_lora_options(parser, GENERATE_TEXTS, strength_only=True)
    parser.add_argument(
        "--width", type=int, metavar="PX", help="width, multiple of 32 (default 1024)"
    )
    parser.add_argument(
        "--height", type=int, metavar="PX", help="height, multiple of 32 (default 1024)"
    )
    parser.add_argument("--steps", type=int, metavar="N", help="sampling steps (default 30)")
    parser.add_argument(
        "--cfg", type=float, metavar="X", help="how closely the prompt is followed (default 6.5)"
    )
    parser.add_argument(
        "--seed", type=int, metavar="N", help="the starting noise, 0 or more (default 42)"
    )
    parser.add_argument(
        "--sampler",
        choices=SAMPLER_NAMES,
        help="er_sde (default, more detail) or euler (simplest, most repeatable)",
    )
    parser.add_argument(
        "--flow-shift",
        type=float,
        metavar="X",
        help="how the noise is spread over the steps (default 3)",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="do not compute the SHA-256 of the checkpoint and the LoRAs for the image metadata "
        "(faster; the image then holds no hashes)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="show what would be used and the memory profile that would be chosen, then stop: "
        "nothing is hashed, written or started",
    )


def check_generate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the LoRAs are too many or --out is not a .png."""
    if args.lora_groups:
        lora_groups(args, parser, GENERATE_TEXTS)
    if args.out is not None and args.out.suffix.lower() != IMAGE_SUFFIX:
        parser.error(
            f"--out must name a file ending in {IMAGE_SUFFIX}, not {args.out.name!r}. Choose a "
            "name like image.png, or leave --out out to use the folder of the images"
        )
