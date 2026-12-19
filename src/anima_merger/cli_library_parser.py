"""The parser of the `library` command. Only argparse and the help texts: building it is instant."""

import argparse
from typing import Any

from anima_merger.cli_library_help import (
    CHOSEN_HELP,
    CIVITAI_ADULT_HELP,
    CIVITAI_ALL_HELP,
    CIVITAI_DESCRIPTION,
    CIVITAI_IMAGES_DESCRIPTION,
    CIVITAI_IMAGES_LIMIT_HELP,
    CIVITAI_NO_ADULT_HELP,
    CIVITAI_NO_IMAGES_HELP,
    CIVITAI_REFRESH_HELP,
    CIVITAI_SITE_DESCRIPTION,
    CIVITAI_SITE_HELP,
    COVER_HELP,
    FORGET_ALL_HELP,
    FORGET_HELP,
    IMPORT_HELP,
    LIBRARY_DESCRIPTION,
    LIBRARY_EXIT_CODES,
    LIBRARY_SUMMARY,
    LIST_BLOCKS_HELP,
    LIST_FOLDER_HELP,
    LIST_FORMAT_HELP,
    LIST_MISSING_HELP,
    LIST_SEARCH_HELP,
    LIST_TYPE_HELP,
    NO_CHOSEN_HELP,
    NO_COVER_HELP,
    NOTE_HELP,
    ONLY_FILE_HELP,
    PROPOSED_HELP,
    SET_DESCRIPTION,
    TAGS_HELP,
    TRIGGERS_HELP,
    TYPE_HELP,
)

LORA_TYPE_CHOICES = ("character", "style", "concept", "detail", "other")
BLOCK_CHOICES = (28, 40, 52)
FORMAT_CHOICES = ("kohya", "peft")
CIVITAI_SITE_CHOICES = ("off", "com", "red", "both")  # as `runtime.settings.CIVITAI_CHOICES`
IMAGE_LIMIT_CHOICES = ("PG", "PG-13", "R", "X", "XXX")  # as `runtime.settings.IMAGE_LIMITS`


def _add_folders(actions: Any) -> None:
    folders = actions.add_parser("folders", help="list, add or remove the folders of the Library")
    steps = folders.add_subparsers(dest="folders_action", metavar="ACTION")
    add = steps.add_parser("add", help="add a folder (its sub-folders too)")
    add.add_argument("folder", metavar="DIR", help="the folder to add")
    remove = steps.add_parser("remove", help="remove a folder; your data stay, waiting")
    remove.add_argument("folder", metavar="DIR", help="the folder to remove")


def _add_list(actions: Any) -> None:
    listing = actions.add_parser("list", help="one line per training, with filters")
    listing.add_argument("--search", metavar="TEXT", default="", help=LIST_SEARCH_HELP)
    listing.add_argument(
        "--type", choices=(*LORA_TYPE_CHOICES, "none"), dest="lora_type", help=LIST_TYPE_HELP
    )
    listing.add_argument("--blocks", type=int, choices=BLOCK_CHOICES, help=LIST_BLOCKS_HELP)
    listing.add_argument(
        "--format", choices=FORMAT_CHOICES, dest="file_format", help=LIST_FORMAT_HELP
    )
    listing.add_argument("--folder", metavar="DIR", help=LIST_FOLDER_HELP)
    listing.add_argument("--missing", action="store_true", help=LIST_MISSING_HELP)


def _add_set(actions: Any) -> None:
    setter = actions.add_parser(
        "set",
        help="write your type, trigger words, tags, note, chosen epoch or cover",
        description=SET_DESCRIPTION,
    )
    setter.add_argument("file", metavar="FILE", help="a LoRA file of the Library")
    setter.add_argument(
        "--type", choices=(*LORA_TYPE_CHOICES, "none"), dest="lora_type", help=TYPE_HELP
    )
    triggers = setter.add_mutually_exclusive_group()
    triggers.add_argument("--triggers", metavar="WORDS", help=TRIGGERS_HELP)
    triggers.add_argument("--proposed-triggers", action="store_true", help=PROPOSED_HELP)
    setter.add_argument("--tags", metavar="TAGS", help=TAGS_HELP)
    setter.add_argument("--note", metavar="TEXT", help=NOTE_HELP)
    setter.add_argument("--only-this-file", action="store_true", help=ONLY_FILE_HELP)
    chosen = setter.add_mutually_exclusive_group()
    chosen.add_argument("--chosen", action="store_true", help=CHOSEN_HELP)
    chosen.add_argument("--no-chosen", action="store_true", help=NO_CHOSEN_HELP)
    cover = setter.add_mutually_exclusive_group()
    cover.add_argument("--cover", metavar="PICTURE", help=COVER_HELP)
    cover.add_argument("--no-cover", action="store_true", help=NO_COVER_HELP)


def _add_civitai(actions: Any) -> None:
    civitai = actions.add_parser(
        "civitai",
        help="look up files on Civitai by SHA-256 (off until you turn it on)",
        description=CIVITAI_DESCRIPTION,
    )
    civitai.add_argument("file", metavar="FILE", nargs="?", help="a LoRA file of the Library")
    civitai.add_argument("--all", action="store_true", help=CIVITAI_ALL_HELP)
    civitai.add_argument("--refresh", action="store_true", help=CIVITAI_REFRESH_HELP)
    civitai.add_argument("--site", choices=CIVITAI_SITE_CHOICES[1:], help=CIVITAI_SITE_HELP)
    civitai.add_argument("--no-images", action="store_true", help=CIVITAI_NO_IMAGES_HELP)
    site = actions.add_parser(
        "civitai-site",
        help="show or choose the Civitai sites the Library may ask (off by default)",
        description=CIVITAI_SITE_DESCRIPTION,
    )
    site.add_argument("choice", nargs="?", choices=CIVITAI_SITE_CHOICES, metavar="CHOICE")
    images = actions.add_parser(
        "civitai-images",
        help="show or choose the Civitai images downloaded, and their highest level",
        description=CIVITAI_IMAGES_DESCRIPTION,
    )
    images.add_argument("choice", nargs="?", choices=("on", "off"), metavar="on|off")
    images.add_argument("--limit", choices=IMAGE_LIMIT_CHOICES, help=CIVITAI_IMAGES_LIMIT_HELP)
    adult = images.add_mutually_exclusive_group()
    adult.add_argument("--adult", action="store_true", default=None, help=CIVITAI_ADULT_HELP)
    adult.add_argument("--no-adult", dest="adult", action="store_false", help=CIVITAI_NO_ADULT_HELP)


def add_library_parser(commands: Any) -> argparse.ArgumentParser:
    """Add the `library` command and its actions to `commands`."""
    parser: argparse.ArgumentParser = commands.add_parser(
        "library",
        help=LIBRARY_SUMMARY,
        description=LIBRARY_DESCRIPTION,
        epilog=LIBRARY_EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    actions = parser.add_subparsers(dest="action", metavar="ACTION")
    _add_folders(actions)
    actions.add_parser("scan", help="read the new and changed files of the Library folders")
    _add_list(actions)
    show = actions.add_parser("show", help="a training and the facts of one of its files")
    show.add_argument("file", metavar="FILE", help="a LoRA file of the Library")
    _add_set(actions)
    forget = actions.add_parser("forget", help="forget data waiting for a file that is gone")
    forget.add_argument("place", metavar="PLACE", nargs="?", help=FORGET_HELP)
    forget.add_argument("--all", action="store_true", help=FORGET_ALL_HELP)
    labels = actions.add_parser(
        "import-labels", help="take the types of a labels file for the trainings without one"
    )
    labels.add_argument("labels", metavar="CSV", help=IMPORT_HELP)
    _add_civitai(actions)
    return parser
