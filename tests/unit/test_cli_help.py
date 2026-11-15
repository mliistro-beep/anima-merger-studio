"""The help of the operation commands is part of the feature: what it does, the likely effect,
when to use it, every option, the limits, and how far each claim is known.

Every check looks at the place where the thing is explained (the line of the method, the block of
the option, the paragraph about it, the line of the exit code), never at the text as a whole: a
word that appears somewhere else must not make a test pass.
"""

import argparse
import subprocess
import sys
from typing import get_args

import pytest

from anima_merger import cli
from anima_merger.cli_merge_options import NEW_BLOCKS_MODES
from anima_merger.cli_parsers import (
    KEEP_PRECISION,
    LORA_FORMATS,
    PRECISIONS,
)
from anima_merger.core.arch import PREFIXES
from anima_merger.core.lora_format.model import LoraFileFormat
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.recipe import Precision as RecipePrecision
from anima_merger.core.remap_merge_map import NewBlocks
from anima_merger.core.weights_presets import PRESETS

COMMANDS = ("merge", "convert", "remap", "recipe")


def _raw(capsys: pytest.CaptureFixture[str], command: str) -> str:
    assert cli.main([command, "--help"]) == 0
    return capsys.readouterr().out


def _words(text: str) -> str:
    return " ".join(text.split())


def paragraph(raw: str, start: str) -> str:
    """The paragraph (text between blank lines) that begins with `start`, on one line."""
    found = [p for p in raw.split("\n\n") if p.startswith(start)]
    assert len(found) == 1, f"{len(found)} paragraphs start with {start!r}"
    return _words(found[0])


def block(raw: str, head: str) -> str:
    """The first line that begins with `head` and the more indented lines after it (the
    description comes before the option list, so the first match is the explanation)."""
    lines = raw.splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith(head))
    taken = [lines[index]]
    for line in lines[index + 1 :]:
        if not line.startswith("   "):
            break
        taken.append(line)
    return _words(" ".join(taken))


def exit_line(raw: str, code: str) -> str:
    """The line of the exit codes table for `code`, with its continuation lines."""
    return block(raw, f"  {code} ")


# --- merge -------------------------------------------------------------------------------


def test_each_method_has_its_label_roles_and_description_in_its_own_block(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _raw(capsys, "merge")
    for info in METHODS.values():
        entry = block(raw, f"  {info.name} [")
        assert entry.startswith(f"{info.name} [{info.reliability}]")
        assert f"models: {', '.join(info.roles)}" in entry
        assert _words(info.description) in entry


def test_each_preset_has_its_description_in_its_own_block_and_flat_says_it_uses_only_high(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _raw(capsys, "merge")
    for name, preset in PRESETS.items():
        entry = block(raw, f"  {name}:")
        assert _words(preset.description.split(". ")[0].rstrip(".")) in entry
    flat = block(raw, "  flat:")
    assert "uses only --high" in flat and "--low is refused" in flat
    assert "uses only --high" not in block(raw, "  ramp_up:")


def test_the_weights_option_block_explains_both_forms_the_decimal_point_and_the_echo(
    capsys: pytest.CaptureFixture[str],
) -> None:
    entry = block(_raw(capsys, "merge"), "  --weights TEXT ")
    assert 'global=0.5, blocks.0-13=0.2, blocks.14-27=0.8"' in entry  # the named form
    assert "plain list is one number per block or group" in entry
    assert "0.5, not 0,5" in entry
    assert "prints the weights back in the named form" in entry


def test_the_preset_and_seed_blocks_explain_the_bounds_and_the_seed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _raw(capsys, "merge")
    preset = block(raw, "  --preset NAME ")
    assert "--low and --high" in preset and "default 0 and 1" in preset
    assert "da verificare su Anima" in preset
    seed = block(raw, "  --random-seed N ")
    assert "same seed" in seed and "saved in the recipe" in seed and "default 0 and 1" in seed


def test_the_order_paragraph_says_the_largest_model_goes_first_as_a(
    capsys: pytest.CaptureFixture[str],
) -> None:
    order = paragraph(_raw(capsys, "merge"), "Order of the models.")
    assert "Put the largest model first as A" in order and "28" in order and "52" in order


def test_the_precision_paragraph_has_keep_the_fp8_loss_the_448_rule_and_the_label(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = paragraph(_raw(capsys, "merge"), "Precision (--precision")
    assert "keep: every tensor keeps the type stored in A" in text
    assert "10% of the values became zero" in text and "above 448" in text
    assert "unverified (da verificare su Anima)" in text


def test_the_prefix_blocks_hash_and_check_paragraphs_each_explain_their_option(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _raw(capsys, "merge")
    assert "model.diffusion_model." in paragraph(raw, "Prefix (--keep-prefix)")
    blocks = paragraph(raw, "New blocks (--new-blocks)")
    assert "keep_a (default)" in blocks and "from_source" in blocks and "unverified" in blocks
    assert "--no-hash skips it" in paragraph(raw, "Hash (--no-hash)")
    check = paragraph(raw, "Check (--check)")
    assert "it creates nothing" in check and "--out is still required with --check" in check
    assert "is in a folder that cannot be written" in check


def test_the_output_paragraph_has_the_never_overwrite_rule_the_partial_file_and_ctrl_c(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for command in ("merge", "convert", "remap"):
        text = paragraph(_raw(capsys, command), "Output files.")
        assert "never written over an existing file" in text
        assert ".partial" in text and "Ctrl+C or an error removes" in text
        assert "leftover of a run that was killed" in text


def test_merge_exit_codes_each_say_their_own_meaning(capsys: pytest.CaptureFixture[str]) -> None:
    raw = _raw(capsys, "merge")
    assert "no error was found" in exit_line(raw, "0")
    assert "nothing is written" in exit_line(raw, "1")
    assert "no weights" in exit_line(raw, "2")
    assert "unfinished file is removed" in exit_line(raw, "130")


@pytest.mark.parametrize("command", ["merge", "convert", "remap"])
def test_the_141_line_says_the_file_may_already_be_written(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    line = exit_line(_raw(capsys, command), "141")
    assert "closed it early" in line and "the file may already be written" in line


# --- convert, remap, recipe --------------------------------------------------------------


def test_convert_explains_each_target_in_its_own_paragraph(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _raw(capsys, "convert")
    assert "exactly one of --precision, --format, --prefix" in paragraph(raw, "Change one thing")
    precision = paragraph(raw, "--precision fp32|bf16|fp16|fp8")
    assert "never for a LoRA" in precision and "above 448" in precision
    assert "unverified (da verificare su Anima)" in precision
    fmt = paragraph(raw, "--format kohya|peft")
    assert "(certo)" in fmt and "alpha / rank" in fmt and "text encoder part" in fmt
    prefix = paragraph(raw, "--prefix net.|model.diffusion_model.")
    assert "net." in prefix and "(certo)" in prefix and "refused as nothing to do" in prefix


def test_remap_explains_the_source_the_stamp_and_why_a_checkpoint_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _raw(capsys, "remap")
    source = paragraph(raw, "--blocks N is the generation")
    assert "--source-blocks N" in source and "remap stamp" in source
    assert "only the minimum, a guess (da verificare su Anima)" in source
    ckpt = paragraph(raw, "A checkpoint is not expanded")
    assert "exits with 1" in ckpt and "anima-merger merge" in ckpt
    assert "is certo" in paragraph(raw, "Move a LoRA")


def test_recipe_explains_what_it_shows_and_each_exit_case(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _raw(capsys, "recipe")
    assert "Only the header of the file is read" in paragraph(raw, "Only the header")
    plain = paragraph(raw, "A file with no recipe")
    assert "exit code is 0" in plain and "newer version" in plain and "exit code is 1" in plain
    shown = paragraph(raw, "Show the recipe")
    assert "reliability label (certo / probabile / da verificare su Anima)" in shown


# --- every option, the parsers, torch ----------------------------------------------------


@pytest.mark.parametrize("command", COMMANDS)
def test_every_option_of_every_command_has_a_help_text(command: str) -> None:
    *_, operations = cli._build_parsers()
    for action in operations[command]._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        assert action.help and len(action.help) > 25, action.dest


def test_the_top_level_help_lists_the_new_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    text = _words(capsys.readouterr().out)
    for command in COMMANDS:
        assert f"{command} " in text


def test_the_parser_choices_match_the_core_vocabulary() -> None:
    from anima_merger.core.precision import Precision

    assert (KEEP_PRECISION, *PRECISIONS) == ("keep", *(p.value for p in Precision))
    assert set(PRECISIONS) | {KEEP_PRECISION} == set(get_args(RecipePrecision))
    assert get_args(NewBlocks) == NEW_BLOCKS_MODES
    assert get_args(LoraFileFormat) == LORA_FORMATS
    assert PREFIXES  # the choices of --prefix are PREFIXES itself


@pytest.mark.parametrize("command", COMMANDS)
def test_the_help_of_each_command_does_not_load_torch(command: str) -> None:
    code = (
        "import sys; from anima_merger.cli import main; "
        f"r = main(['{command}', '--help']); sys.exit(r or int('torch' in sys.modules))"
    )
    done = subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "usage: anima-merger" in done.stdout
