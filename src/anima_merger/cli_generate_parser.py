"""The options of `generate`. Only argparse, the LoRA groups and the help are imported here, so
building the parser (and `--help`) stays instant and never loads torch or pydantic.

The defaults are those of the request (`preview/request.py`, which needs pydantic): an option left
out is not passed on, and the request fills it in. The limits are checked by the request when the
command runs, with messages that say what to use. A test compares the names and numbers written
here with the request.
"""

import argparse
from pathlib import Path

from anima_merger.cli_lora_groups import (
    GENERATE_TEXTS,
    GROUPS_DEST,
    add_lora_options,
    lora_groups,
)
from anima_merger.cli_merge_options import (
    DEFAULT_METHOD,
    DEFAULT_NEW_BLOCKS,
    MERGE_ONLY_OPTIONS,
    WEIGHTS_HELP,
    add_method_and_weights,
    add_new_blocks,
)
from anima_merger.cli_merge_usage import check_merge_args
from anima_merger.runtime.paths import DEFAULT_IMAGES_HELP

SAMPLER_NAMES = ("er_sde", "euler")
IMAGE_SUFFIX = ".png"


_MERGE_OPTIONS_TEXT = "--method, --weights, --preset, --random-seed, --low, --high, --new-blocks"
_EXPLORE_OPTIONS_TEXT = "--method, --low, --high, --new-blocks"
_WEIGHTS_AFTER_LORA = (
    "--weights comes after a --lora, but in generate a LoRA only takes --strength: --weights is "
    "the weights of --merge. Write --weights before the first --lora (for example: --merge A B "
    "--weights global=0.5 --lora x.safetensors --strength 0.8)"
)
_WEIGHTS_HELP = (
    f"{WEIGHTS_HELP}. Here these are the weights of --merge, not of a LoRA: write it before the "
    "first --lora"
)


def _merge_help(*, with_model: bool, with_weights: bool) -> str:
    options = _MERGE_OPTIONS_TEXT if with_weights else _EXPLORE_OPTIONS_TEXT
    return (
        f"{'instead of --model: ' if with_model else ''}merge these checkpoints in memory, in the "
        "order of their roles (A first, then B, then C or the others, as the method says), and "
        "make the image with the result; the merged model is not saved (see the text above). The "
        f"options below ({options}) are those of 'anima-merger merge' and need --merge"
    )


class _MergeWeights(argparse.Action):
    """`--weights` of `generate`: the weights of the merge. Since a LoRA of `bake` takes a
    `--weights` of its own, one written after a `--lora` is refused, so it is never read as the
    weights of that LoRA by mistake."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, GROUPS_DEST, ()):
            parser.error(_WEIGHTS_AFTER_LORA)
        setattr(namespace, self.dest, values)


def add_generate_options(
    parser: argparse.ArgumentParser,
    *,
    with_out: bool = True,
    required: bool = True,
    with_merge: bool = True,
    with_model: bool = True,
    with_weights: bool = True,
) -> None:
    """The options of the command, `--lora` and `--strength` included. `grid` shares them and
    gives its own `--out`, so it asks for none here. With `required` False the model and the
    prompt may be left out (`grid --queue` takes them from the lines of its file). Without
    `with_merge` (`blocks`) there is only `--model`, and the options of the merge are not offered
    but still read as not given. Without `with_model` the checkpoint is only given as `--merge`
    (`explore`), and without `with_weights` the method and the weights are left to the caller
    (`explore` draws the weights itself): `--new-blocks` stays."""
    # Without `with_merge` the group has the single member `--model`: the group stays so that
    # `required` and the messages of the usage error are the same as in `generate`.
    source = parser.add_mutually_exclusive_group(required=required)
    if with_model:
        source.add_argument(
            "--model",
            type=Path,
            metavar="CKPT",
            help="the Anima checkpoint (.safetensors, only read); its block count is read from it",
        )
    if with_merge:
        source.add_argument(
            "--merge",
            type=Path,
            nargs="+",
            metavar="MODEL",
            help=_merge_help(with_model=with_model, with_weights=with_weights),
        )
    else:
        parser.set_defaults(merge=None, **{dest: None for dest, _ in MERGE_ONLY_OPTIONS})
    parser.add_argument(
        "--prompt",
        required=required,
        metavar="TEXT",
        help="what to draw, up to 4000 characters; write --prompt=TEXT if it starts with a dash",
    )
    parser.add_argument(
        "--negative",
        metavar="TEXT",
        help="what to keep out of the image, up to 4000 characters (default none)",
    )
    if with_out:
        parser.add_argument(
            "--out",
            type=Path,
            metavar="FILE",
            help="the PNG to write; it must end in .png, must not exist (nothing is ever "
            "overwritten) and its folder must exist. Default: MODEL_sSEED_DATE-TIME.png in the "
            f"folder of the images of the settings, else {DEFAULT_IMAGES_HELP}",
        )
    add_lora_options(parser, GENERATE_TEXTS, strength_only=True)
    if with_merge:
        if with_weights:
            add_method_and_weights(
                parser,
                method_default=None,
                weights_action=_MergeWeights,
                weights_help=_WEIGHTS_HELP,
            )
        add_new_blocks(parser, default=None)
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


def _check_merge_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """The options of the merge need --merge; with it, the usage rules of `merge` apply and the
    defaults of `merge` are filled in."""
    if args.merge is None:
        for destination, flag in MERGE_ONLY_OPTIONS:
            if getattr(args, destination) is not None:
                parser.error(
                    f"{flag} only makes sense with --merge. Add --merge A B (the checkpoints to "
                    f"merge) instead of --model, or drop {flag}"
                )
        return
    args.method = DEFAULT_METHOD if args.method is None else args.method
    args.new_blocks = DEFAULT_NEW_BLOCKS if args.new_blocks is None else args.new_blocks
    check_merge_args(argparse.Namespace(**{**vars(args), "models": args.merge}), parser)


def check_base_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the LoRAs are too many or the options of the merge do not
    fit (what `generate` and `grid` share)."""
    _check_merge_options(args, parser)
    if args.lora_groups:
        lora_groups(args, parser, GENERATE_TEXTS)


def check_generate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the LoRAs are too many, --out is not a .png, or the options
    of the merge do not fit."""
    check_base_args(args, parser)
    if args.out is not None and args.out.suffix.lower() != IMAGE_SUFFIX:
        parser.error(
            f"--out must name a file ending in {IMAGE_SUFFIX}, not {args.out.name!r}. Choose a "
            "name like image.png, or leave --out out to use the folder of the images"
        )
