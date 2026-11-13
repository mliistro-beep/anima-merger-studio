"""`compat --epochs` driven through main(): exit codes, errors, Ctrl+C, files and the terminal."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_compat_epochs
from anima_merger.core.compat_epochs import compare_epochs
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_cli_helpers import run_compat, wider_lora
from tests.unit.compat_helpers import factors_lora, random_fn
from tests.unit.epochs_cli_helpers import growing_training
from tests.unit.epochs_helpers import scaled, write_epochs


@pytest.fixture(scope="module")
def training(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    return growing_training(tmp_path_factory.mktemp("epochs_run") / "run")


def _json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def test_a_folder_is_a_report_with_exit_zero_and_nothing_on_the_error_stream(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", training[0].parent)
    assert (code, err) == (0, "")
    assert out.startswith("Epoch comparison: 5 epochs of the training 'run'\n")
    assert out.rstrip().splitlines()[-1].startswith("  Weights do not tell the quality")


def test_a_folder_and_the_list_of_its_files_give_the_same_report(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code_folder, folder_out, _ = run_compat(capsys, "--epochs", training[0].parent)
    code_list, list_out, _ = run_compat(capsys, "--epochs", *training)
    assert (code_folder, code_list) == (0, 0)
    assert folder_out == list_out and folder_out


def test_the_list_in_another_order_gives_the_same_report(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _, forward, _ = run_compat(capsys, "--epochs", *training)
    _, backward, _ = run_compat(capsys, "--epochs", *reversed(training))
    assert forward == backward


def test_a_strength_applies_to_every_epoch(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    full, half = tmp_path / "full.json", tmp_path / "half.json"
    assert run_compat(capsys, "--epochs", *training, "--json", full)[0] == 0
    assert run_compat(capsys, "--epochs", *training, "--strength", "0.5", "--json", half)[0] == 0
    for one, other in zip(_json(full)["epochs"], _json(half)["epochs"], strict=True):
        assert other["norm"] == pytest.approx(0.5 * one["norm"], rel=1e-5)
        assert other["cosine_final"] == pytest.approx(one["cosine_final"], abs=1e-5)


def test_block_weights_apply_to_every_epoch(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "weighted.json"
    code, _, _ = run_compat(
        capsys, "--epochs", *training, "--weights", "blocks.5=0", "--json", dest
    )
    assert code == 0
    blocks = _json(dest)["blocks"]
    assert blocks[5]["norms"] == [0.0] * 5
    assert all(n > 0 for n in blocks[6]["norms"])


def test_a_weights_text_that_does_not_fit_is_exit_one_naming_the_file(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "r.json"
    code, out, err = run_compat(
        capsys, "--epochs", *training, "--weights", "blocks.99=0.5", "--json", dest
    )
    assert (code, out) == (1, "")
    assert err.startswith("anima-merger: error: LoRA 1 (run-000001.safetensors)")
    assert not dest.exists()


def test_source_blocks_is_accepted_for_every_epoch(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run_compat(capsys, "--epochs", *training, "--source-blocks", "28")
    assert (code, err) == (0, "")


def test_a_base_adds_the_column_vs_base(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = make_checkpoint(tmp_path, dtype="F32", seed=3)
    code, out, _ = run_compat(capsys, "--epochs", *training, "--base", base)
    assert code == 0 and "vs base" in out
    code, plain, _ = run_compat(capsys, "--epochs", *training)
    assert "vs base" not in plain


def test_a_missing_base_names_it_and_is_exit_one(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(
        capsys, "--epochs", *training, "--base", tmp_path / "nobase.safetensors"
    )
    assert (code, out) == (1, "")
    assert "base checkpoint (nobase.safetensors)" in err and "was not found" in err


def test_a_lora_given_as_the_base_is_exit_one(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run_compat(capsys, "--epochs", *training, "--base", training[0])
    assert code == 1 and "not a checkpoint" in err


def test_a_missing_epoch_file_is_a_usage_error_before_any_reading(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", training[0], tmp_path / "gone.safetensors")
    assert (code, out) == (2, "")
    assert f"'{tmp_path / 'gone.safetensors'}' was not found. Check the path" in err
    assert "LoRA 2" not in err


def test_the_same_file_twice_is_exit_one_with_what_to_do(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", training[0], training[0])
    assert (code, out) == (1, "")
    assert "the same file was given twice" in err and "give each epoch once" in err


def test_two_files_with_the_same_epoch_are_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    meta = {"ss_epoch": "3"}
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), metadata=meta)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2), metadata=meta)
    code, out, err = run_compat(capsys, "--epochs", a, b)
    assert (code, out) == (1, "")
    assert "have the same epoch" in err and "Remove the copy" in err


def test_files_made_for_other_model_sizes_are_exit_one_and_nothing_is_written(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wide = wider_lora(tmp_path, "wide.safetensors")
    dest = tmp_path / "r.csv"
    code, out, err = run_compat(capsys, "--epochs", training[0], wide, "--csv", dest)
    assert (code, out) == (1, "")
    assert err.startswith("anima-merger: error: ") and not dest.exists()


def test_an_empty_folder_is_exit_one_with_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", tmp_path)
    assert (code, out) == (1, "")
    assert "there are no .safetensors files in this folder" in err


def test_a_missing_folder_is_exit_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run_compat(capsys, "--epochs", tmp_path / "nothing")
    assert (code, out) == (2, "")
    assert f"'{tmp_path / 'nothing'}' was not found. Check the path" in err
    assert "was given one file" not in err


def test_a_folder_of_two_trainings_is_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_epochs(tmp_path, [random_fn(1), random_fn(2)], output_name="one")
    write_epochs(tmp_path, [random_fn(3), random_fn(4)], output_name="two")
    code, out, err = run_compat(capsys, "--epochs", tmp_path)
    assert (code, out) == (1, "")
    assert "files of 2 different trainings" in err


def test_a_folder_with_one_file_is_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    factors_lora(tmp_path, "only.safetensors", random_fn(1))
    code, out, err = run_compat(capsys, "--epochs", tmp_path)
    assert (code, out) == (1, "")
    assert "Add at least one more epoch" in err


def test_a_folder_with_more_than_30_epochs_is_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_epochs(tmp_path, [scaled(random_fn(1), 1.0 + n / 100) for n in range(31)])
    code, out, err = run_compat(capsys, "--epochs", tmp_path)
    assert (code, out) == (1, "")
    assert "31 epochs were given, but a comparison takes at most 30" in err


def test_epochs_without_any_order_say_so_in_the_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", scaled(random_fn(1), 1.2))
    code, out, _ = run_compat(capsys, "--epochs", a, b)
    assert code == 0
    assert "  Order: in the order you gave the files" in out
    assert "Findings (2):" in out and "so the epochs are taken in the order you gave" in out
    assert out.startswith(
        "Epoch comparison: 2 files whose training names differ, so they may not be epochs of "
        "one LoRA (see Findings)\n"
    )


def test_the_json_and_the_csv_are_written_after_the_report(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_dest, csv_dest = tmp_path / "r.json", tmp_path / "r.csv"
    code, out, err = run_compat(
        capsys, "--epochs", *training, "--json", json_dest, "--csv", csv_dest
    )
    assert (code, err) == (0, "")
    lines = out.splitlines()
    assert lines[-2].startswith(f"Written: {json_dest} (")
    assert lines[-1].startswith(f"CSV written: {csv_dest} (")
    assert _json(json_dest)["kind"] == "compat_epochs"
    assert csv_dest.read_text(encoding="utf-8").startswith("position,file,epoch,steps,scope,")


@pytest.mark.parametrize(
    ("option", "name"),
    [("--json", "taken.json"), ("--json", "r.txt"), ("--csv", "taken.csv"), ("--csv", "r.json")],
)
def test_a_destination_that_is_not_valid_stops_the_run_before_any_work(
    option: str,
    name: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "taken.json").write_text("keep")
    (tmp_path / "taken.csv").write_text("keep")

    def never(*args: object, **kwargs: object) -> object:
        raise AssertionError("the work started")

    monkeypatch.setattr(cli_compat_epochs, "compare_epochs", never)
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    first.write_bytes(b"")
    second.write_bytes(b"")
    code, out, err = run_compat(capsys, "--epochs", first, second, option,
                                tmp_path / name)  # fmt: skip
    assert (code, out) == (1, "")
    assert err.startswith("anima-merger: error: ")
    assert "LoRA 1" not in err  # the files were never read
    assert (tmp_path / "taken.json").read_text() == "keep"
    assert (tmp_path / "taken.csv").read_text() == "keep"


def test_ctrl_c_is_exit_130_and_nothing_is_written(
    training: list[Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_compat_epochs, "compare_epochs", interrupted)
    json_dest, csv_dest = tmp_path / "r.json", tmp_path / "r.csv"
    code, out, err = run_compat(
        capsys, "--epochs", *training, "--json", json_dest, "--csv", csv_dest
    )
    assert (code, out) == (130, "")
    assert err == "Epoch comparison cancelled; nothing was written.\n"
    assert not json_dest.exists() and not csv_dest.exists()


def test_the_progress_goes_to_the_error_stream_in_bytes(
    training: list[Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    marker: Callable[[int, int], None] = lambda done, total: None  # noqa: E731

    def progress(stream: Any, phase: str) -> Callable[[int, int], None]:
        seen.append((stream, phase))
        return marker

    monkeypatch.setattr(cli_compat_epochs, "byte_progress", progress)
    asked: list[Any] = []
    real = compare_epochs

    def spy(request: Any, *, progress: Any = None, cancel: Any = None) -> Any:
        asked.append(progress)
        return real(request, progress=progress, cancel=cancel)

    monkeypatch.setattr(cli_compat_epochs, "compare_epochs", spy)
    assert run_compat(capsys, "--epochs", *training)[0] == 0
    assert asked == [marker]
    assert [phase for _, phase in seen] == ["epochs"]


BAD_CHARS = ("\x1b", "‮", "​", "\x07")


def test_nothing_from_the_names_reaches_the_terminal_raw(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evil = "ev\x1b[2J‮il​\x07"
    paths = write_epochs(tmp_path, [random_fn(1), scaled(random_fn(1), 1.3)], output_name=evil)
    json_dest = tmp_path / "r‮\x1b.json"
    code, out, err = run_compat(capsys, "--epochs", *paths, "--json", json_dest)
    assert code == 0
    for bad in BAD_CHARS:
        assert bad not in out and bad not in err
    assert "the name of the training is not known" in out  # an unclean output name is not used
    assert "ev<U+001B>[2J<U+202E>il<U+200B><U+0007>-000001.safetensors" in out


def test_a_missing_file_with_control_characters_is_shown_safely(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", training[0], tmp_path / "gone\x1b‮.safetensors")
    assert (code, out) == (2, "")
    for bad in BAD_CHARS:
        assert bad not in err
    assert "gone\\x1b\\u202e.safetensors" in err


STRENGTH_ZERO = (
    "--strength 0 sets every module of every epoch to zero, so there is nothing to compare. "
    "Give a strength other than 0 (the default is 1)"
)


def test_strength_zero_says_that_the_option_leaves_nothing_to_compare(
    training: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "r.json"
    code, out, err = run_compat(
        capsys, "--epochs", training[0].parent, "--strength", "0", "--json", dest
    )
    assert (code, out) == (1, "")
    assert err == f"anima-merger: error: {STRENGTH_ZERO}\n"
    assert not dest.exists()


def test_weights_that_zero_every_module_say_so_and_what_to_do(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", *training, "--weights", "global=0")
    assert (code, out) == (1, "")
    assert err == (
        "anima-merger: error: --weights 'global=0' sets every module of the DiT of every epoch "
        "to zero, so there is nothing to compare. Change --weights so that some block keeps a "
        "weight above 0, or leave --weights out\n"
    )


def test_weights_that_keep_one_block_are_not_refused(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run_compat(capsys, "--epochs", *training, "--weights", "global=0,blocks.3=1")
    assert (code, err) == (0, "")


def test_files_that_only_train_the_text_encoder_keep_the_original_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [
        factors_lora(
            tmp_path,
            f"te{k}.safetensors",
            random_fn(k),
            text_encoder=True,
            only=lambda m: m.text_encoder,
            metadata={"ss_epoch": str(k)},
        )
        for k in (1, 2)
    ]
    code, out, err = run_compat(capsys, "--epochs", *paths)
    assert (code, out) == (1, "")
    assert err == (
        "anima-merger: error: the files do not train any module of the DiT (only text encoder "
        "modules were found), so there is nothing to compare. Give LoRAs of the DiT, the part "
        "that makes the images\n"
    )
    code, _, err = run_compat(capsys, "--epochs", *paths, "--strength", "0")
    assert code == 1 and "only text encoder modules were found" in err


WITH_WEIGHTS = (
    "     This strength was computed with your --weights and holds together with them: use the "
    "same --weights with it."
)


def test_weights_that_change_something_are_said_next_to_the_ready_strength(
    training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run_compat(capsys, "--epochs", *training, "--weights", "blocks.5=0.5")
    lines = out.splitlines()
    assert code == 0
    ready = next(n for n, line in enumerate(lines) if "ready to use: --strength" in line)
    assert lines[ready + 1] == WITH_WEIGHTS


@pytest.mark.parametrize("extra", [(), ("--weights", "global=1"), ("--strength", "0.5")])
def test_without_weights_that_change_something_the_text_has_no_such_line(
    extra: tuple[str, ...], training: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run_compat(capsys, "--epochs", *training, *extra)
    assert code == 0 and "ready to use: --strength" in out
    assert "--weights" not in "\n".join(
        line for line in out.splitlines() if line.startswith("     ")
    )


def test_a_real_run_with_30_epoch_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fns = [scaled(random_fn(1), 1.0 + n / 50) for n in range(30)]
    paths = write_epochs(tmp_path, fns)
    dest = tmp_path / "r.json"
    code, out, err = run_compat(capsys, "--epochs", *paths, "--json", dest)
    assert (code, err) == (0, "")
    assert out.startswith("Epoch comparison: 30 epochs of the training 'run'\n")
    document = _json(dest)
    assert len(document["epochs"]) == 30
    assert [item["epoch"] for item in document["epochs"]] == list(range(1, 31))


def test_weights_on_a_training_of_40_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = write_epochs(tmp_path, [scaled(random_fn(1), c) for c in (1.0, 1.5, 2.0)], blocks=40)
    dest = tmp_path / "r.json"
    code, _, err = run_compat(
        capsys, "--epochs", *paths, "--weights", "blocks.35=0", "--json", dest
    )
    assert (code, err) == (0, "")
    document = _json(dest)
    assert document["target_blocks"] == 40 and len(document["blocks"]) == 40
    assert document["blocks"][35]["norms"] == [0.0] * 3
    assert all(n > 0 for n in document["blocks"][34]["norms"])


def test_epochs_of_28_and_40_blocks_are_refused_together(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "small").mkdir()
    (tmp_path / "large").mkdir()
    small = write_epochs(tmp_path / "small", [random_fn(1), random_fn(2)], blocks=28)
    large = write_epochs(tmp_path / "large", [random_fn(1), random_fn(2)], blocks=40)
    dest = tmp_path / "r.json"
    code, out, err = run_compat(capsys, "--epochs", small[0], large[1], "--json", dest)
    assert (code, out) == (1, "")
    assert not dest.exists()
    assert err == (
        "anima-merger: error: the files were made for different generations of Anima: "
        "'run-000001.safetensors' (28 blocks), 'run.safetensors' (40 blocks). A LoRA of "
        "another generation is not an epoch of the same training (it is not moved to the "
        "other generation here). Give only files of one training\n"
    )


def test_names_with_bidi_characters_and_a_newline_are_escaped_in_the_json_and_the_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evil = "ev‮il\nx"
    paths = write_epochs(tmp_path, [random_fn(1), scaled(random_fn(1), 1.3)], output_name=evil)
    json_dest, csv_dest = tmp_path / "r.json", tmp_path / "r.csv"
    code, out, _ = run_compat(capsys, "--epochs", *paths, "--json", json_dest, "--csv", csv_dest)
    assert code == 0
    shown = "ev<U+202E>il<U+000A>x"
    for text in (json_dest.read_text(encoding="utf-8"), csv_dest.read_text(encoding="utf-8")):
        assert shown in text
        assert "‮" not in text and "‮" not in text
        assert "il\nx" not in text and "il\\nx" not in text
    document = _json(json_dest)
    assert [item["name"] for item in document["epochs"]] == [
        f"{shown}-000001.safetensors",
        f"{shown}.safetensors",
    ]
    assert "‮" not in out and "il\nx" not in out
