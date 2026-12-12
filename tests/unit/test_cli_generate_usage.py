"""`generate`: the command line, its help and its limits (nothing here starts a generation)."""

import subprocess
import sys
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_generate_help import generate_description
from anima_merger.cli_generate_parser import SAMPLER_NAMES
from anima_merger.cli_lora_groups import GENERATE_LORA_LIMIT
from anima_merger.preview.request import MAX_LORAS, SAMPLERS, GenerationRequest

REQUIRED = ("generate", "--model", "m.safetensors", "--prompt", "a cat")


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as stop:
        cli._parse(list(argv))
    assert stop.value.code == 2
    return capsys.readouterr().err


def test_the_names_and_limits_written_for_the_parser_match_the_request() -> None:
    assert SAMPLER_NAMES == SAMPLERS
    assert GENERATE_LORA_LIMIT == MAX_LORAS


def test_every_value_that_is_not_given_is_left_to_the_request() -> None:
    args = cli._parse(list(REQUIRED))

    assert (args.width, args.height, args.steps, args.cfg, args.seed) == (None,) * 5
    assert (args.sampler, args.flow_shift, args.negative, args.out) == (None,) * 4
    assert (args.no_hash, args.check, args.lora_groups) == (False, False, ())


def test_the_values_given_are_read_with_their_types() -> None:
    args = cli._parse(
        [
            *REQUIRED,
            "--negative", "blurry", "--out", "x.png", "--width", "512", "--height", "768",
            "--steps", "20", "--cfg", "4.5", "--seed", "9", "--sampler", "euler",
            "--flow-shift", "2.5", "--no-hash", "--check",
        ]
    )  # fmt: skip

    assert (args.width, args.height, args.steps, args.cfg, args.seed) == (512, 768, 20, 4.5, 9)
    assert (args.sampler, args.flow_shift, args.negative) == ("euler", 2.5, "blurry")
    assert args.out == Path("x.png")
    assert args.no_hash and args.check


def test_loras_take_a_strength_each() -> None:
    args = cli._parse(
        [*REQUIRED, "--lora", "a.safetensors", "--strength", "0.5", "--lora", "b.safetensors"]
    )

    assert [(g.path.name, g.strength) for g in args.lora_groups] == [
        ("a.safetensors", 0.5),
        ("b.safetensors", None),
    ]


@pytest.mark.parametrize("option", ["--source-blocks"])
def test_the_other_options_of_a_lora_do_not_exist_here(
    capsys: pytest.CaptureFixture[str], option: str
) -> None:
    err = usage_error(capsys, *REQUIRED, "--lora", "a.safetensors", option, "1")
    assert "unrecognized arguments" in err


def test_a_strength_before_any_lora_says_where_to_put_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *REQUIRED, "--strength", "0.5")
    assert "comes before any --lora" in err


def test_a_strength_that_is_not_a_number_says_what_to_write(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *REQUIRED, "--lora", "a.safetensors", "--strength", "nan")
    assert "not a finite number" in err


def test_more_loras_than_the_limit_is_a_usage_error_with_advice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    loras = [part for n in range(17) for part in ("--lora", f"{n}.safetensors")]

    err = usage_error(capsys, *REQUIRED, *loras)

    assert "17 LoRAs were given, but an image takes at most 16" in err
    assert "bake" in err


@pytest.mark.parametrize("name", ["image.jpg", "image", "image.png.partial"])
def test_the_output_must_be_a_png(capsys: pytest.CaptureFixture[str], name: str) -> None:
    err = usage_error(capsys, *REQUIRED, "--out", name)
    assert "--out must name a file ending in .png" in err


def test_the_output_suffix_is_not_case_sensitive() -> None:
    assert cli._parse([*REQUIRED, "--out", "IMAGE.PNG"]).out == Path("IMAGE.PNG")


@pytest.mark.parametrize("missing", ["--model", "--prompt"])
def test_the_model_and_the_prompt_are_required(
    capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    argv = list(REQUIRED)
    at = argv.index(missing)
    del argv[at : at + 2]

    err = usage_error(capsys, *argv)

    assert missing in err


def test_a_sampler_that_does_not_exist_lists_the_choices(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *REQUIRED, "--sampler", "ddim")
    assert "er_sde" in err and "euler" in err


def test_a_prompt_with_a_dash_needs_the_equals_sign(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli._parse(["generate", "--model", "m", "--prompt=-a cat"]).prompt == "-a cat"
    usage_error(capsys, "generate", "--model", "m", "--prompt", "-cat")


def test_the_help_says_the_things_a_user_needs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["generate", "--help"]) == 0
    out = " ".join(capsys.readouterr().out.split())

    for phrase in (
        "85 to 152 seconds",
        "RTX 3060",
        "probabile",
        "da verificare su Anima",
        "certo",
        "close Krita",
        "anima-merger setup --reinstall-app",
        "anima-merger remap",
        "never written over a file that exists",
        "Only file names are saved, never folders",
        "standard",
        "block_swap",
        "low_vram",
        "--no-hash",
        "--check",
        "exit codes:",
        "130",
        "--prompt=-text",
    ):
        assert phrase in out, phrase


def test_the_defaults_and_limits_in_the_help_are_those_of_the_request() -> None:
    text = " ".join(generate_description().split())
    defaults = GenerationRequest.model_fields

    assert f"{defaults['width'].default}x{defaults['height'].default}" in text
    assert f"{defaults['steps'].default} steps" in text
    assert f"CFG {defaults['cfg'].default}" in text
    assert f"seed {defaults['seed'].default}" in text
    assert "multiples of 32 from 256 to 4096" in text
    assert "up to 16" in text
    assert "4000 characters" in text
    assert "from -10 to 10" in text


def test_the_command_is_listed_in_the_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    assert "generate" in capsys.readouterr().out


def test_building_the_parser_does_not_load_torch_or_pydantic() -> None:
    code = (
        "import sys; from anima_merger import cli; cli._parse(['generate', '--model', 'm', "
        "'--prompt', 'p', '--lora', 'l', '--strength', '1']); "
        "sys.exit(int('torch' in sys.modules or 'pydantic' in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603
    assert done.returncode == 0


def test_the_help_does_not_load_torch() -> None:
    code = (
        "import sys; from anima_merger.cli import main; r = main(['generate', '--help']); "
        "sys.exit(r or int('torch' in sys.modules or 'pydantic' in sys.modules))"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], check=False, capture_output=True
    )
    assert done.returncode == 0


def test_the_help_does_not_promise_that_nothing_is_left_and_says_what_can_stay(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["generate", "--help"]) == 0
    out = " ".join(capsys.readouterr().out.split())

    assert "nothing is left behind" not in out
    assert "cancelled with Ctrl+C; nothing was written" not in out
    assert "image that was already complete stays" in out
    assert "stays as NAME.png.partial" in out and "the message says where" in out


def test_the_help_says_that_the_same_image_needs_the_same_machine_and_profile(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["generate", "--help"]) == 0
    out = " ".join(capsys.readouterr().out.split())

    assert "values and files gives the same image (certo)" not in out
    assert "on the same machine with the same memory profile (probabile)" in out


def test_the_help_says_when_the_hashes_were_taken_and_what_a_missing_gpu_means(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["generate", "--help"]) == 0
    out = " ".join(capsys.readouterr().out.split())

    assert "are those of the files when they were hashed, just before the generation" in out
    assert "no usable GPU" in out and "on the CPU" in out and "hours (probabile)" in out
    assert "ending in .safetensors, in lowercase" in out


def test_the_short_help_of_the_sampler_agrees_with_the_long_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["generate", "--help"]) == 0

    assert "most repeatable" not in " ".join(capsys.readouterr().out.split())
