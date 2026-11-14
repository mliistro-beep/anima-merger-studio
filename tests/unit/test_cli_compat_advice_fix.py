"""The `fix_conflict` suggestion of `compat` on the command line: a ready-to-use command."""

import json
import shlex
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_compat_advice import suggestion_lines
from anima_merger.cli_lora_groups import LoraGroup
from tests.unit.compat_cli_helpers import (
    collide_in,
    lora_pair_partial,
    lora_pair_same,
    lora_pair_unrelated,
    run_compat,
)
from tests.unit.compat_helpers import factors_lora, run_paths

READY = "     ready to use: "
UNUSUAL = "the file name has unusual characters, so the command is not shown ready"


def ready_line(out: str) -> str:
    (line,) = [x for x in out.splitlines() if x.startswith(READY + "anima-merger compat-fix")]
    return line[len(READY) :]


def parsed(line: str) -> object:
    argv = shlex.split(line)
    assert argv[0] == "anima-merger"
    return cli._parse(argv[1:])


def test_compat_prints_a_ready_command_with_the_lora_to_keep_and_the_one_to_fix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_partial(tmp_path)
    code, out, err = run_compat(capsys, "--lora", a, "--lora", b)
    assert (code, err) == (0, "")
    assert ready_line(out) == (
        f"anima-merger compat-fix --keep {a} --fix {b} --out NEW.safetensors"
    )
    assert "[da verificare su Anima]" in next(x for x in out.splitlines() if "compat-fix" in x)


def test_the_ready_command_is_read_back_by_the_real_parser(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_partial(tmp_path)
    _, out, _ = run_compat(capsys, "--lora", a, "--lora", b)
    args = parsed(ready_line(out))
    assert (args.keep, args.fix, args.out) == (a, b, Path("NEW.safetensors"))  # type: ignore[attr-defined]


def test_the_source_blocks_given_to_compat_are_kept_in_the_ready_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_partial(tmp_path)
    argv = ("--lora", a, "--source-blocks", "28", "--lora", b, "--source-blocks", "28")
    _, out, _ = run_compat(capsys, *argv)
    line = ready_line(out)
    assert line == (
        f"anima-merger compat-fix --keep {a} --keep-source-blocks 28 --fix {b} "
        "--fix-source-blocks 28 --out NEW.safetensors"
    )
    args = parsed(line)
    assert (args.keep_source_blocks, args.fix_source_blocks) == (28, 28)  # type: ignore[attr-defined]


@pytest.mark.parametrize("which", ["first", "second"])
def test_only_the_source_blocks_that_were_given_are_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], which: str
) -> None:
    a, b = lora_pair_partial(tmp_path)
    given: tuple[str | Path, ...] = ("--lora", a, "--source-blocks", "28", "--lora", b)
    if which == "second":
        given = ("--lora", a, "--lora", b, "--source-blocks", "28")
    _, out, _ = run_compat(capsys, *given)
    args = parsed(ready_line(out))
    expected = (28, None) if which == "first" else (None, 28)
    assert (args.keep_source_blocks, args.fix_source_blocks) == expected  # type: ignore[attr-defined]


def test_the_strengths_and_block_weights_of_compat_are_not_in_the_ready_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_partial(tmp_path)
    argv = ("--lora", a, "--strength", "0.7", "--lora", b, "--strength", "0.9")
    code, out, _ = run_compat(capsys, *argv, "--weights", "global=0.5")
    assert code == 0
    line = ready_line(out)
    assert "--strength" not in line and "--weights" not in line and "0.7" not in line
    args = parsed(line)
    assert (args.keep, args.fix) == (a, b)  # type: ignore[attr-defined]


def test_names_with_spaces_and_quotes_are_quoted_for_a_shell(tmp_path: Path) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "my lora's one.safetensors", fn_a)
    b = factors_lora(tmp_path, "two.safetensors", fn_b)
    lines = suggestion_lines(run_paths(a, b), (LoraGroup(a), LoraGroup(b)))
    line = next(x for x in lines if "compat-fix" in x and x.startswith(READY))
    argv = shlex.split(line[len(READY) :])
    assert argv[argv.index("--keep") + 1] == str(a)
    assert argv[argv.index("--fix") + 1] == str(b)


@pytest.mark.parametrize(
    "name",
    ["evil\x1b[31m.safetensors", "bell\x07.safetensors", "bidi‮.safetensors", "zw​.x"],
)
def test_a_path_with_unusual_characters_gets_a_note_and_no_ready_line(
    tmp_path: Path, name: str
) -> None:
    a, b = lora_pair_partial(tmp_path)
    lines = suggestion_lines(run_paths(a, b), (LoraGroup(a), LoraGroup(Path("/x") / name)))
    assert not any("\x1b" in x or "\x07" in x or "‮" in x or "​" in x for x in lines)
    assert not any("compat-fix --keep" in x for x in lines)
    note = [x for x in lines if UNUSUAL in x]
    assert len(note) == 1 and "type the names by hand" in note[0]


def test_an_invalid_byte_in_a_path_gets_the_note_too(tmp_path: Path) -> None:
    a, b = lora_pair_partial(tmp_path)
    bad = Path("/x/" + b"bad\xff.safetensors".decode("utf-8", "surrogateescape"))
    lines = suggestion_lines(run_paths(a, b), (LoraGroup(bad), LoraGroup(b)))
    assert any(UNUSUAL in x for x in lines) and not any("compat-fix --keep" in x for x in lines)


def test_a_relative_path_that_starts_with_a_dash_is_written_with_a_dot_slash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = lora_pair_partial(tmp_path)
    (tmp_path / "-one.safetensors").write_bytes(a.read_bytes())
    monkeypatch.chdir(tmp_path)
    _, out, _ = run_compat(capsys, "--lora", "./-one.safetensors", "--lora", b.name)
    line = ready_line(out)
    assert "--keep ./-one.safetensors --fix two.safetensors" in line
    args = parsed(line)
    assert (args.keep, args.fix) == (Path("-one.safetensors"), Path("two.safetensors"))  # type: ignore[attr-defined]
    again = shlex.split(line)  # and `compat` reads the dotted name back as a path
    assert cli._parse(["compat", "--lora", again[again.index("--keep") + 1], "--lora", "two"])


def test_without_the_groups_the_file_names_are_used(tmp_path: Path) -> None:
    a, b = lora_pair_partial(tmp_path)
    lines = suggestion_lines(run_paths(a, b))
    assert (
        READY + "anima-merger compat-fix --keep one.safetensors --fix two.safetensors "
        "--out NEW.safetensors"
    ) in lines


def test_a_green_pair_has_no_ready_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    _, out, _ = run_compat(capsys, "--lora", a, "--lora", b)
    assert "compat-fix" not in out


def test_two_nearly_identical_loras_get_no_ready_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_same(tmp_path)
    code, out, _ = run_compat(capsys, "--lora", a, "--lora", b)
    assert code == 0 and "compat-fix" not in out


def test_the_json_of_compat_holds_the_suggestion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_partial(tmp_path)
    dest = tmp_path / "r.json"
    assert run_compat(capsys, "--lora", a, "--lora", b, "--json", dest)[0] == 0
    kinds = [s["kind"] for s in json.loads(dest.read_text())["suggestions"]]
    assert "fix_conflict" in kinds


def test_epochs_never_suggest_the_fix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = lora_pair_same(tmp_path)
    code, out, _ = run_compat(capsys, "--epochs", a, b)
    assert code == 0
    assert "compat-fix" not in out and "fix_conflict" not in out


def test_without_the_suggestion_there_is_no_ready_command(tmp_path: Path) -> None:
    a, b = lora_pair_partial(tmp_path)
    report = run_paths(a, b)
    kept = tuple(s for s in report.suggestions if s.kind != "fix_conflict")
    assert not any("compat-fix" in x for x in suggestion_lines(replace(report, suggestions=kept)))
