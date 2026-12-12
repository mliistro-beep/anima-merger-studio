"""`--heatmap` on analyze, compare and compat, through main() on tiny synthetic models."""

import re
from pathlib import Path

import pytest

from anima_merger import cli_heatmap
from anima_merger.cli import main
from anima_merger.cli_events import EventSink, use_sink
from anima_merger.heatmap import InvalidHeatmapData, NothingToMap
from tests.unit.analyze_helpers import write_model
from tests.unit.cli_analyze_lora_helpers import make_lora
from tests.unit.compat_cli_helpers import lora_pair_partial, lora_pair_unrelated
from tests.unit.compat_helpers import factors_lora, random_fn

ANSI = re.compile(r"\x1b\[[0-9;]*m")
BARS = "▁▂▃▄▅▆▇█"
LAYER1 = "blocks.5.mlp.layer1.weight"


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    return write_model(
        tmp_path / "model.safetensors",
        fill=lambda k, s: float(int(k.split(".")[1]) + 1) if k.startswith("blocks.") else 1.0,
    )


@pytest.fixture
def models(tmp_path: Path) -> tuple[Path, Path]:
    a = write_model(tmp_path / "a.safetensors")
    b = write_model(tmp_path / "b.safetensors", fill=lambda k, s: 1.5 if k == LAYER1 else 1.0)
    return a, b


def _same_without_the_map(with_map: str, without: str) -> None:
    assert with_map.startswith(without)


# --- analyze ------------------------------------------------------------------------------


def test_analyze_of_a_checkpoint_appends_the_map_and_changes_nothing_before_it(
    checkpoint: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, plain, _ = run(capsys, "analyze", checkpoint)
    code, out, err = run(capsys, "analyze", checkpoint, "--heatmap")
    assert (code, err) == (0, "")
    _same_without_the_map(out, plain)
    added = out[len(plain) :]
    assert "L2 norm" in added and any(bar in added for bar in BARS)
    assert "Reliability of the numbers: certo" in added
    assert not ANSI.search(out)  # captured output is not a terminal


def test_analyze_of_a_lora_appends_one_row_per_component(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lora = make_lora(tmp_path)
    _, plain, _ = run(capsys, "analyze", lora)
    code, out, _ = run(capsys, "analyze", lora, "--heatmap")
    assert code == 0
    _same_without_the_map(out, plain)
    added = out[len(plain) :]
    for part in ("all", "self_attn", "cross_attn", "mlp", "adaln"):
        assert re.search(rf"^{part}\s", added, re.MULTILINE), part


def test_without_the_flag_the_output_has_no_map(
    checkpoint: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run(capsys, "analyze", checkpoint)
    assert "Reliability of the numbers" not in out and not any(bar in out for bar in BARS)


def test_header_only_with_the_flag_says_why_there_is_no_map_and_exits_0(
    checkpoint: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, "analyze", checkpoint, "--header-only", "--heatmap")
    assert (code, err) == (0, "")
    assert "Heat map: not drawn" in out and "--header-only" in out


def test_a_lora_variant_with_the_flag_says_why_there_is_no_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.cli_analyze_lora_helpers import make_loha

    code, out, _ = run(capsys, "analyze", make_loha(tmp_path), "--heatmap")
    assert code == 0 and "Heat map: not drawn" in out


# --- compare ------------------------------------------------------------------------------


def test_compare_appends_the_map_of_the_distance(
    models: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _, plain, _ = run(capsys, "compare", *models)
    code, out, err = run(capsys, "compare", *models, "--heatmap")
    assert (code, err) == (0, "")
    _same_without_the_map(out, plain)
    added = out[len(plain) :]
    assert "distance" in added.lower() and "mlp" in added and "█" in added


# --- compat -------------------------------------------------------------------------------


def test_compat_appends_the_maps_of_the_worst_pair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_partial(tmp_path)
    args = ("compat", "--lora", a, "--lora", b)
    _, plain, _ = run(capsys, *args)
    code, out, err = run(capsys, *args, "--heatmap")
    assert (code, err) == (0, "")
    _same_without_the_map(out, plain)
    added = out[len(plain) :]
    assert "more in LoRA 1" in added and "more in LoRA 2" in added
    assert "overlap" in added.lower()


def test_compat_with_all_pairs_draws_the_maps_of_every_pair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    c = factors_lora(tmp_path, "three.safetensors", random_fn(3))
    args = ("compat", "--lora", a, "--lora", b, "--lora", c)
    _, one, _ = run(capsys, *args, "--heatmap")
    _, every, _ = run(capsys, *args, "--heatmap", "--all-pairs")
    assert one.count("more in LoRA") < every.count("more in LoRA")


def test_compat_epochs_refuses_the_flag_with_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    code, out, err = run(capsys, "compat", "--epochs", a, b, "--heatmap")
    assert (code, out) == (2, "")
    assert "--heatmap does not apply to --epochs" in err and "Remove --heatmap" in err


# --- colours and events -------------------------------------------------------------------


def _terminal(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    monkeypatch.setattr(cli_heatmap, "_stdout_is_tty", lambda: True)
    for name in ("NO_COLOR", "COLORTERM", "TERM"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)


def test_on_a_truecolor_terminal_the_map_is_painted(
    checkpoint: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, COLORTERM="truecolor", TERM="xterm")
    _, out, _ = run(capsys, "analyze", checkpoint, "--heatmap")
    assert "\x1b[48;2;" in out


def test_no_color_on_a_terminal_gives_the_characters(
    checkpoint: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, COLORTERM="truecolor", TERM="xterm", NO_COLOR="1")
    _, out, _ = run(capsys, "analyze", checkpoint, "--heatmap")
    assert "\x1b" not in out and "█" in out


def test_the_width_of_the_terminal_wraps_the_map(
    checkpoint: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "50")
    _, out, _ = run(capsys, "analyze", checkpoint, "--heatmap")
    assert max(len(line) for line in out.splitlines() if line.startswith("all")) <= 50
    assert sum(line.startswith("block") for line in out.splitlines()) > 1


def test_with_events_the_map_goes_through_the_printers_as_plain_characters(
    checkpoint: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _terminal(monkeypatch, COLORTERM="truecolor", TERM="xterm")  # even on a terminal
    code = main(["--events", "analyze", str(checkpoint), "--heatmap"])
    out = capsys.readouterr().out
    assert code == 0
    assert "\\u001b" not in out and "\x1b" not in out
    assert "█" in out and '"type":"line"' in out


def test_the_central_printer_is_used_for_the_map_lines(
    checkpoint: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    stream = io.StringIO()
    _terminal(monkeypatch, COLORTERM="truecolor", TERM="xterm")
    with use_sink(EventSink(stream)):
        code = main(["analyze", str(checkpoint), "--heatmap"])
    assert code == 0
    assert "\x1b" not in stream.getvalue() and "Reliability of the numbers" in stream.getvalue()
    assert capsys.readouterr().out == ""


def test_help_describes_the_flag(capsys: pytest.CaptureFixture[str]) -> None:
    for command in ("analyze", "compare", "compat"):
        code, out, _ = run(capsys, command, "--help")
        assert code == 0 and "--heatmap" in out


# --- the exports and the plain output do not change ---------------------------------------


def _export_runs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, command: tuple[str | Path, ...]
) -> None:
    """Run the command without and with the flag, with the same --json and --csv names: the
    files are byte for byte the same, and the output differs only by the map."""
    json_path, csv_path = tmp_path / "out.json", tmp_path / "out.csv"
    options = ("--json", json_path, "--csv", csv_path)
    _, plain_out, _ = run(capsys, *command, *options)
    plain_files = (json_path.read_bytes(), csv_path.read_bytes())
    json_path.unlink()
    csv_path.unlink()
    code, mapped_out, err = run(capsys, *command, *options, "--heatmap")
    assert (code, err) == (0, "")
    assert (json_path.read_bytes(), csv_path.read_bytes()) == plain_files
    plain_lines, mapped_lines = plain_out.splitlines(), mapped_out.splitlines()
    split = next(n for n, line in enumerate(plain_lines) if line.startswith("Written"))
    assert mapped_lines[:split] == plain_lines[:split]
    assert mapped_lines[-(len(plain_lines) - split) :] == plain_lines[split:]
    assert len(mapped_lines) > len(plain_lines)


def test_analyze_exports_are_the_same_with_the_map(
    checkpoint: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "ck").mkdir()
    _export_runs(capsys, tmp_path / "ck", ("analyze", checkpoint))


def test_analyze_lora_exports_are_the_same_with_the_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "lo").mkdir()
    _export_runs(capsys, tmp_path / "lo", ("analyze", make_lora(tmp_path)))


def test_compare_exports_are_the_same_with_the_map(
    models: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "cm").mkdir()
    _export_runs(capsys, tmp_path / "cm", ("compare", *models))


def test_compat_exports_are_the_same_with_the_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_partial(tmp_path)
    (tmp_path / "cp").mkdir()
    _export_runs(capsys, tmp_path / "cp", ("compat", "--lora", a, "--lora", b))


def test_without_the_flag_two_runs_give_the_same_output_and_no_map(
    checkpoint: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, first, _ = run(capsys, "analyze", checkpoint)
    _, second, _ = run(capsys, "analyze", checkpoint)
    assert first == second and "Heat map" not in first and "Scale:" not in first


# --- a map that cannot be drawn never stops the command ------------------------------------


def test_a_map_that_fails_is_told_in_one_line_and_the_exports_are_still_written(
    checkpoint: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(_: object) -> object:
        raise InvalidHeatmapData("block 99 \x1b[31m is out of range")

    monkeypatch.setattr("anima_merger.cli_analyze.heatmap_from_checkpoint", broken)
    json_path = tmp_path / "ok.json"
    code, out, err = run(capsys, "analyze", checkpoint, "--heatmap", "--json", json_path)
    assert (code, err) == (0, "")
    assert json_path.is_file()
    assert "Heat map: not drawn: block 99 <U+001B>[31m is out of range" in out
    assert "\x1b" not in out


def test_the_not_drawn_reason_is_made_safe(
    checkpoint: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_: object) -> object:
        raise NothingToMap("why\r\x07")

    monkeypatch.setattr("anima_merger.cli_analyze.heatmap_from_checkpoint", broken)
    _, out, _ = run(capsys, "analyze", checkpoint, "--heatmap")
    assert "\r" not in out and "\x07" not in out and "<U+000D><U+0007>" in out


def test_a_columns_that_is_not_a_number_does_not_break_the_map(
    checkpoint: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for columns in ("abc", "-40"):
        monkeypatch.setenv("COLUMNS", columns)
        code, out, _ = run(capsys, "analyze", checkpoint, "--heatmap")
        assert code == 0 and "Reliability of the numbers" in out


def test_the_help_says_when_the_characters_replace_the_colours(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, out, _ = run(capsys, "analyze", "--help")
    text = " ".join(out.split())
    assert "piped" in text and "--events" in text and "NO_COLOR" in text
    assert "characters" in text
