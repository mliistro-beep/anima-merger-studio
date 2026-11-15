"""`generate`: a script that fails, is cancelled or dies, and what is left on disk."""

import sys
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.preview.command import Launch
from anima_merger.preview.run_process import KILL_GRACE_S, ChildStartError, spawn_process
from tests.unit.generate_helpers import (
    FakeChild,
    Spawner,
    checkpoint,
    data_dir,
    link_models,
    make_home,
    output_of,
    success_child,
    use_spawner,
)
from tests.unit.test_preview_run_process import SCRIPT


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], home: Path, *extra: str) -> tuple[int, str, str]:
    code = main(["generate", "--model", str(checkpoint(home)), "--prompt", "p", *extra])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def leaves_partial(launch: Launch) -> None:
    output = output_of(launch)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_name(output.name + ".partial").write_bytes(b"half")


def generated_files(home: Path) -> list[str]:
    folder = data_dir(home) / "generated"
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else []


def test_an_error_of_the_script_is_the_message_and_exit_1_with_nothing_left(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)
        return FakeChild(["PARTIAL: created", "ERROR: The generation failed (RuntimeError): x"], 1)

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, home)

    assert code == 1
    assert "The generation failed (RuntimeError): x" in err
    assert generated_files(home) == []


def test_running_out_of_gpu_memory_says_what_to_close(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(
        monkeypatch,
        lambda launch: FakeChild(["ERROR: Out of GPU memory even with the lightest profile."], 3),
    )

    code, _, err = run(capsys, home)

    assert code == 1
    assert "Out of GPU memory even with the lightest profile." in err
    assert "Close the programs that use the GPU (Krita, ComfyUI, a browser)" in err


def test_a_ram_message_of_the_script_is_not_given_the_gpu_advice_twice(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    text = (
        "Not enough free system RAM: about 7000 MiB needed, 3000 MiB available. "
        "Close other programs."
    )
    use_spawner(monkeypatch, lambda launch: FakeChild([f"ERROR: {text}"], 3))

    _, _, err = run(capsys, home)

    assert text in err
    assert "Krita" not in err


def test_another_error_code_keeps_the_message_as_it_is(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(
        monkeypatch,
        lambda launch: FakeChild(
            ["ERROR: There is already a file named x: it was not replaced."], 1
        ),
    )

    _, _, err = run(capsys, home)

    assert "it was not replaced." in err and "Krita" not in err


def test_a_script_that_dies_without_the_final_line_is_reported_with_its_last_lines(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)
        return FakeChild(
            [
                "PARTIAL: created",
                "STEP: 1/30",
                "Traceback (most recent call last):",
                "KeyError: 'x'",
            ],
            1,
        )

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, home)

    assert code == 1
    assert "ended with exit code 1 without saying why" in err
    assert "Its last lines: Traceback (most recent call last): | KeyError: 'x'" in err
    assert "anima-merger setup --check" in err
    assert generated_files(home) == []


def test_a_script_killed_by_a_signal_says_the_memory_may_have_run_out(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch, lambda launch: FakeChild([], -9))

    code, _, err = run(capsys, home)

    assert code == 1
    assert "stopped by signal 9 before saving the image" in err
    assert "may have run out of memory" in err


def test_a_script_that_ends_well_without_saying_it_saved_the_image_is_a_failure(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch, lambda launch: FakeChild(["INFO: hello", "some noise"], 0))

    code, _, err = run(capsys, home)

    assert code == 1
    assert "ended without saying that the image was saved. Its last lines: some noise" in err


def test_a_script_that_says_the_image_is_saved_but_it_is_not_there_is_a_failure(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch, lambda launch: FakeChild([f"IMAGE: {output_of(launch)}"], 0))

    code, out, err = run(capsys, home)

    assert code == 1
    assert "Image written" not in out
    assert "ended without saying that the image was saved" in err


def test_an_image_there_with_no_final_line_and_exit_0_is_still_a_failure_with_the_code(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        return FakeChild(["INFO: x"], 0, on_end=lambda: _write(output_of(launch)))

    use_spawner(monkeypatch, lambda launch: _with_parent(child(launch), launch))

    code, _, err = run(capsys, home)

    assert code == 1
    assert "ended with exit code 0 without saying why" in err


def _write(path: Path) -> None:
    path.write_bytes(b"x")


def _with_parent(child: FakeChild, launch: Launch) -> FakeChild:
    output_of(launch).parent.mkdir(parents=True, exist_ok=True)
    return child


def test_ctrl_c_stops_the_script_removes_the_unfinished_image_and_exits_130(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)
        return FakeChild(["PARTIAL: created", "STEP: 1/30"], interrupt=True)

    spawner = use_spawner(monkeypatch, child)

    code, out, err = run(capsys, home)

    assert code == 130
    assert err.strip() == "Generation cancelled; nothing was written."
    assert "Image written" not in out
    assert spawner.children[0].stopped_with == [KILL_GRACE_S]  # type: ignore[attr-defined]
    assert generated_files(home) == []


def test_ctrl_c_after_the_image_was_named_says_so_and_keeps_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        output_of(launch).parent.mkdir(parents=True, exist_ok=True)
        output_of(launch).write_bytes(b"png")
        return FakeChild(["PARTIAL: created", f"IMAGE: {output_of(launch)}"], interrupt=True)

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, home)

    assert code == 130
    assert "cancelled after the image was written" in err
    assert len(generated_files(home)) == 1


def test_ctrl_c_while_the_files_are_hashed_starts_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)

    def interrupted(request: object) -> dict[str, str]:
        raise KeyboardInterrupt

    monkeypatch.setattr("anima_merger.cli_generate.file_hashes", interrupted)

    code, _, err = run(capsys, home)

    assert code == 130
    assert "nothing was written" in err
    assert spawner.launches == []


def test_a_script_that_cannot_start_is_an_error_that_says_to_run_the_setup(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def cannot(launch: Launch) -> FakeChild:
        raise ChildStartError("The generation could not be started. Run 'anima-merger setup'")

    monkeypatch.setattr("anima_merger.cli_generate._SPAWN", cannot)

    code, _, err = run(capsys, home)

    assert code == 1
    assert "Run 'anima-merger setup'" in err
    assert generated_files(home) == []


def test_an_unfinished_file_that_cannot_be_removed_is_said(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)
        return FakeChild(["PARTIAL: created", "ERROR: it failed"], 1)

    use_spawner(monkeypatch, child)
    original = Path.unlink

    def unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self.name.endswith(".partial"):
            raise PermissionError(13, "denied")
        original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "unlink", unlink)

    code, _, err = run(capsys, home)

    assert code == 1
    assert ".png.partial could not be removed; delete it by hand" in err


def test_a_good_run_leaves_no_unfinished_file(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch, success_child)

    code, _, _ = run(capsys, home)

    assert code == 0
    assert [name for name in generated_files(home) if name.endswith(".partial")] == []


def test_the_spawner_of_the_tests_keeps_what_it_started(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner: Spawner = use_spawner(monkeypatch)

    run(capsys, home)

    assert len(spawner.launches) == len(spawner.children) == 1


def partial_of(launch: Launch) -> Path:
    output = output_of(launch)
    return output.with_name(output.name + ".partial")


def test_a_partial_that_was_not_made_by_this_run_is_never_deleted(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)  # created by someone else: the script never said it was its own
        return FakeChild(["ERROR: it failed"], 1)

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, home)

    assert code == 1
    assert "could not be removed" not in err
    assert len(generated_files(home)) == 1 and generated_files(home)[0].endswith(".partial")


def test_ctrl_c_does_not_delete_a_partial_that_is_not_this_runs(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)
        return FakeChild(["STEP: 1/30"], interrupt=True)

    use_spawner(monkeypatch, child)

    code, _, _ = run(capsys, home)

    assert code == 130
    assert generated_files(home)[0].endswith(".partial")


def kept_by_the_fake_script(launch: Launch) -> object:
    """The fake script in a real process: it makes the image and finds its name taken."""
    fake = Launch(
        Path(sys.executable),
        ("-I", str(SCRIPT), "kept", str(output_of(launch))),
        launch.env,
        output_of(launch).parent,
    )
    return spawn_process(fake)


def test_an_image_that_could_not_take_its_name_is_kept_and_the_message_says_where(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anima_merger.cli_generate._SPAWN", kept_by_the_fake_script)
    (home / "pics").mkdir()

    code, _, err = run(capsys, home, "--out", str(home / "pics" / "a.png"))

    kept = home / "pics" / "a.png.partial"
    assert code == 1
    assert kept.read_bytes() == b"finished image"
    assert (home / "pics" / "a.png").read_bytes() == b"theirs"  # never replaced
    assert f"kept as {kept}" in err
    assert "rename that file to a .png name of your choice" in err
    assert "--out" in err and "could not be removed" not in err


def test_ctrl_c_after_the_image_was_kept_leaves_it_and_says_where(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)
        output_of(launch).write_bytes(b"theirs")
        lines = ["PARTIAL: created", f"KEPT: {partial_of(launch)}"]
        return FakeChild(lines, interrupt=True)

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, home)

    assert code == 130
    assert ".png.partial" in err and "Rename that file" in err
    assert any(name.endswith(".partial") for name in generated_files(home))


def test_a_file_made_by_someone_else_is_not_called_the_image_of_a_cancelled_run(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        leaves_partial(launch)
        output_of(launch).write_bytes(b"theirs")  # appears while the script works
        return FakeChild(["PARTIAL: created", "STEP: 1/30"], interrupt=True)

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, home)

    assert code == 130
    assert err.strip() == "Generation cancelled; nothing was written."
    assert [n for n in generated_files(home) if n.endswith(".png")] != []  # theirs, untouched


def test_an_image_named_just_before_the_stop_is_still_reported_as_written(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch: Launch) -> FakeChild:
        output_of(launch).parent.mkdir(parents=True, exist_ok=True)
        output_of(launch).write_bytes(b"png")  # named, partial gone, IMAGE line not yet read
        return FakeChild(["PARTIAL: created"], interrupt=True)

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, home)

    assert code == 130
    assert "cancelled after the image was written" in err
