"""The grid script, with the loading and sampling calls replaced by recording fakes (no GPU,
no sd-scripts, no Pillow): what is loaded how many times, what is saved with which texts, and what
the script says."""

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.preview.grid_job import GridJob, GridJobCell, create_grid_job_file, grid_job_of
from anima_merger.preview.grid_script import parse_grid_options
from anima_merger.preview.request import generation_request
from anima_merger.preview.script_run import ImageExists, PartialExists, Profile, parse_profiles
from anima_merger.runtime_scripts import generate, generate_grid
from tests.unit.test_runtime_scripts_generate import LIGHT, PROFILE

DEVICE = torch.device("cpu")
LORA_A = {"path": Path("/l/a.safetensors"), "strength": 0.5}
LORA_B = {"path": Path("/l/a.safetensors"), "strength": 0.9}


class FakeLatents:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.on_cpu = False

    def cpu(self) -> "FakeLatents":
        self.on_cpu = True
        return self


class Fakes:
    """Replaces the calls into torch and sd-scripts; records them in the order they happen."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.fail: dict[tuple[str, int], BaseException] = {}
        self.current_profile = ""
        patches = {
            "inference_args": self._args,
            "encode_texts": self._encode,
            "load_dit": self._dit,
            "cross_attention": self._cross,
            "sample": self._sample,
            "load_vae": self._vae,
            "save": self._save,
            "free": lambda device: self.calls.append(("free",)),
            "set_strategies": lambda options: None,
            "free_mib": lambda device: 20000,
            "system_ram_mib": lambda: 20000,
        }
        for name, fake in patches.items():
            monkeypatch.setattr(generate_grid, name, fake)

    def _args(self, ami: Any, options: Any, profile: Profile) -> Any:
        return types.SimpleNamespace(dit=options.dit, number=options.number, profile=profile)

    def _encode(self, ami: Any, args: Any, device: Any, texts: Any) -> dict[str, list[str]]:
        self.calls.append(("encode", tuple(texts)))
        return {text: [text] for text in texts}

    def _dit(self, ami: Any, args: Any, options: Any, profile: Profile, device: Any) -> str:
        self.calls.append(("dit", options.dit, options.loras, profile.name, profile.blocks_to_swap))
        self._maybe_fail("dit", options.number)
        return f"dit:{options.dit}"

    def _cross(self, dit: Any, embed: Any, device: Any) -> str:
        return f"cond:{embed[0]}"

    def _sample(
        self, ami: Any, dit: Any, options: Any, profile: Any, conds: Any, device: Any
    ) -> Any:
        self.calls.append(("sample", options.number, options.seed, conds))
        self._maybe_fail("sample", options.number)
        return FakeLatents(options.seed)

    def _vae(self, args: Any, profile: Profile) -> str:
        self.calls.append(("vae", profile.name))
        return "vae"

    def _save(self, pixels: Any, output: Path, texts: dict[str, str], **kwargs: Any) -> None:
        self.calls.append(("save", output.name, pixels, texts, kwargs))
        self._maybe_fail("save", int(output.stem.split("_")[1]))

    def _maybe_fail(self, step: str, number: int) -> None:
        error = self.fail.pop((step, number), None)
        if error is not None:
            raise error

    def names(self) -> list[str]:
        return [call[0] for call in self.calls if call[0] != "free"]


def ami() -> Any:
    return types.SimpleNamespace(
        decode_latent=lambda vae, latents, device: ("pixels", latents.seed)
    )


def cell(number: int, folder: Path, **values: object) -> GridJobCell:
    values = {"checkpoint": folder / "a.safetensors", "blocks": 28, "prompt": "a cat", **values}
    request = generation_request(values)
    return GridJobCell(
        number=number,
        output=folder / f"cell_{number:02d}.png",
        request=request,
        png_parameters=f"parameters {number}",
        png_settings=json.dumps({"number": number}),
    )


def job_of(*cells: GridJobCell) -> GridJob:
    """The job, with the stamp of every model file (made here: only its stamp is read)."""
    files = {path for cell in cells for path in cell.request.model_files}
    for path in files:
        path.write_bytes(b"model")
    return grid_job_of(cells, total=len(cells), stamps=take_stamps(sorted(files)))


def options(profiles: list[dict[str, Any]] | None = None) -> Any:
    return parse_grid_options(
        [
            "--sd_scripts",
            "/s",
            "--qwen3",
            "/q",
            "--vae",
            "/v",
            "--grid_job",
            "/j",
            "--profiles",
            json.dumps(profiles or [PROFILE]),
        ]  # fmt: skip
    )


def make(
    fakes: Fakes, job: GridJob, profile: dict[str, Any] = PROFILE, done: set[int] | None = None
) -> generate_grid.GridState:
    state = generate_grid.GridState(set(done or ()))
    generate_grid.make_cells(ami(), options(), job, Profile(**profile), DEVICE, state)
    return state


def test_the_texts_are_encoded_once_the_model_loaded_once_and_the_vae_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = Fakes(monkeypatch)
    job = job_of(*(cell(n, tmp_path, seed=n) for n in (1, 2, 3)))

    state = make(fakes, job)

    assert fakes.names() == [
        "encode", "dit", "sample", "sample", "sample", "vae", "save", "save", "save",
    ]  # fmt: skip
    assert fakes.calls[0] == ("encode", ("a cat", ""))
    assert [c[2] for c in fakes.calls if c[0] == "sample"] == [1, 2, 3]
    assert state.done == {1, 2, 3}
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "CELL: 1/3", "CELL: 2/3", "CELL: 3/3",
        f"IMAGE: {tmp_path / 'cell_01.png'}", f"IMAGE: {tmp_path / 'cell_02.png'}",
        f"IMAGE: {tmp_path / 'cell_03.png'}",
    ]  # fmt: skip


def test_each_cell_is_saved_with_its_own_texts_and_its_latents_come_from_the_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes = Fakes(monkeypatch)

    make(fakes, job_of(cell(1, tmp_path, seed=7), cell(2, tmp_path, seed=8)))

    saves = [c for c in fakes.calls if c[0] == "save"]
    assert [(s[1], s[2]) for s in saves] == [
        ("cell_01.png", ("pixels", 7)),
        ("cell_02.png", ("pixels", 8)),
    ]
    assert saves[1][3] == {"parameters": "parameters 2", "anima_merger_studio": '{"number": 2}'}
    assert all(s[4] == {"name_partial": True} for s in saves)


def test_cells_that_load_the_same_model_share_the_load_and_the_others_get_their_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes = Fakes(monkeypatch)
    job = job_of(
        cell(1, tmp_path, loras=[LORA_A]),
        cell(2, tmp_path, loras=[LORA_B]),
        cell(3, tmp_path, loras=[LORA_A], seed=5),
        cell(4, tmp_path, loras=[LORA_B], seed=5),
    )

    make(fakes, job)

    assert [c[2] for c in fakes.calls if c[0] == "dit"] == [
        (("/l/a.safetensors", 0.5),), (("/l/a.safetensors", 0.9),),
    ]  # fmt: skip
    assert [c[1] for c in fakes.calls if c[0] == "sample"] == [1, 3, 2, 4]
    assert fakes.names().count("vae") == 1 and fakes.names().count("encode") == 1
    saved = [c[1] for c in fakes.calls if c[0] == "save"]
    assert saved == ["cell_01.png", "cell_03.png", "cell_02.png", "cell_04.png"]


def test_a_model_with_fewer_blocks_swaps_its_own_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes = Fakes(monkeypatch)
    job = job_of(
        cell(1, tmp_path, checkpoint=tmp_path / "big.safetensors", blocks=40),
        cell(2, tmp_path),
    )

    make(fakes, job, LIGHT)

    assert [(c[3], c[4]) for c in fakes.calls if c[0] == "dit"] == [
        ("low_vram", 38),
        ("low_vram", 26),
    ]


def test_cells_that_are_done_are_not_made_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes = Fakes(monkeypatch)
    job = job_of(*(cell(n, tmp_path, seed=n) for n in (1, 2, 3)))

    state = make(fakes, job, done={1, 3})

    assert [c[1] for c in fakes.calls if c[0] == "sample"] == [2] and state.done == {1, 2, 3}
    assert fakes.calls[0] == ("encode", ("a cat", ""))


def test_nothing_is_loaded_when_every_cell_is_done(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes = Fakes(monkeypatch)

    make(fakes, job_of(cell(1, tmp_path)), done={1})

    assert "dit" not in fakes.names()


def test_the_current_image_is_known_for_the_error_that_names_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fakes = Fakes(monkeypatch)
    fakes.fail[("save", 2)] = ImageExists("x")
    state = generate_grid.GridState(set())

    with pytest.raises(ImageExists):
        generate_grid.make_cells(
            ami(), options(), job_of(cell(1, tmp_path), cell(2, tmp_path, seed=3)),
            Profile(**PROFILE), DEVICE, state,  # type: ignore[arg-type]
        )  # fmt: skip

    assert state.done == {1} and state.current == str(tmp_path / "cell_02.png")


def run_grid(job: GridJob, profiles: list[dict[str, Any]]) -> tuple[int, generate_grid.GridState]:
    state = generate_grid.GridState(set())
    code = generate_grid.run(
        ami(), options(profiles), job, parse_profiles(json.dumps(profiles)), state
    )
    return code, state


def test_after_an_out_of_memory_the_next_profile_makes_only_the_cells_not_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = Fakes(monkeypatch)
    fakes.fail[("sample", 3)] = torch.OutOfMemoryError()
    job = job_of(
        cell(1, tmp_path, loras=[LORA_A]),
        cell(2, tmp_path, loras=[LORA_B]),
        cell(3, tmp_path, loras=[LORA_B], seed=5),
    )

    code, state = run_grid(job, [PROFILE, LIGHT])

    assert code == 0 and state.done == {1, 2, 3}
    assert [(c[1], c[3]) for c in fakes.calls if c[0] == "dit"] == [
        (str(tmp_path / "a.safetensors"), "standard"),
        (str(tmp_path / "a.safetensors"), "standard"),
        (str(tmp_path / "a.safetensors"), "low_vram"),
    ]  # fmt: skip
    assert [c[1] for c in fakes.calls if c[0] == "sample"] == [1, 2, 3, 2, 3]
    assert [c[1] for c in fakes.calls if c[0] == "save"] == [
        "cell_01.png", "cell_02.png", "cell_03.png",
    ]  # fmt: skip
    out = capsys.readouterr().out
    assert "WARN: Out of GPU memory with standard, trying low_vram." in out
    assert "PROFILE: low_vram" in out


def test_when_every_profile_runs_out_the_exit_code_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Fakes(monkeypatch)
    job = job_of(cell(1, tmp_path))

    def always(*args: Any) -> Any:
        raise torch.OutOfMemoryError

    monkeypatch.setattr(generate_grid, "load_dit", always)

    code, _ = run_grid(job, [PROFILE])

    assert code == 3
    assert "Out of GPU memory even with the lightest profile." in capsys.readouterr().out


def run_main(monkeypatch: pytest.MonkeyPatch, job_file: Path, profiles: str | None = None) -> int:
    argv = [
        "generate_grid", "--sd_scripts", "/none", "--qwen3", "/q", "--vae", "/v",
        "--profiles", profiles or json.dumps([PROFILE]), "--grid_job", str(job_file),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "anima_minimal_inference", types.ModuleType("fake"))
    return generate_grid.main()


def job_file(tmp_path: Path, *cells: GridJobCell) -> Path:
    return create_grid_job_file(tmp_path / "work", job_of(*cells))


def test_profiles_that_are_missing_or_unreadable_are_an_error_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = job_file(tmp_path, cell(1, tmp_path))

    assert run_main(monkeypatch, path, "[]") == 1
    assert run_main(monkeypatch, path, "not json") == 1

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "ERROR: No memory profile given."
    assert lines[1].startswith("ERROR: the memory profiles cannot be read")


def test_a_job_that_cannot_be_read_stops_before_sd_scripts_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "grid-x.json"
    bad.write_text("{}")
    sys.modules.pop("anima_minimal_inference", None)

    code = run_main(monkeypatch, bad)

    assert code == 1
    assert "not a valid grid request" in capsys.readouterr().out


def test_an_image_that_is_already_there_is_said_before_anything_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = job_file(tmp_path, cell(1, tmp_path))
    (tmp_path / "cell_01.png").write_bytes(b"mine")

    assert run_main(monkeypatch, path) == 1

    out = capsys.readouterr().out
    assert out.startswith("ERROR: There is already a file named") and "was not replaced" in out
    assert (tmp_path / "cell_01.png").read_bytes() == b"mine"


def test_a_lora_that_cannot_be_read_is_an_error_line_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lora = {"path": tmp_path / "gone.safetensors", "strength": 1.0}
    path = job_file(tmp_path, cell(1, tmp_path, loras=[lora]), cell(2, tmp_path, loras=[lora]))

    assert run_main(monkeypatch, path) == 1

    assert capsys.readouterr().out.count("cannot be read") == 1


def test_a_run_that_ends_well_is_exit_0_and_a_failure_names_the_image_being_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = job_file(tmp_path, cell(1, tmp_path), cell(2, tmp_path, seed=3))
    seen: list[str] = []

    def fine(ami: Any, options: Any, job: Any, profiles: Any, state: Any) -> int:
        seen.append("ran")
        return 0

    monkeypatch.setattr(generate_grid, "run", fine)
    assert run_main(monkeypatch, path) == 0

    def failing(ami: Any, options: Any, job: Any, profiles: Any, state: Any) -> int:
        state.current = str(tmp_path / "cell_02.png")
        raise ImageExists("x")

    monkeypatch.setattr(generate_grid, "run", failing)
    assert run_main(monkeypatch, path) == 1

    out = capsys.readouterr().out
    assert seen == ["ran"] and f"{tmp_path / 'cell_02.png'}.partial" in out


@pytest.mark.parametrize(
    ("error", "fragment"),
    [
        (PartialExists("x"), "left as it is"),
        (MemoryError(), "Not enough RAM for the generation"),
        (RuntimeError("boom"), "The generation failed (RuntimeError): boom"),
    ],
)
def test_the_other_failures_are_error_lines_too(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error: BaseException,
    fragment: str,
) -> None:
    path = job_file(tmp_path, cell(1, tmp_path))

    def failing(*args: Any) -> int:
        raise error

    monkeypatch.setattr(generate_grid, "run", failing)

    assert run_main(monkeypatch, path) == 1
    assert fragment in capsys.readouterr().out


def test_a_model_that_changed_since_the_command_started_ends_the_group_with_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = Fakes(monkeypatch)
    job = job_of(cell(1, tmp_path))
    (tmp_path / "a.safetensors").write_bytes(b"changed model file")

    code = generate.guarded_run(
        lambda: run_grid(job, [PROFILE])[0], output=lambda: "", merging=True
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "The temporary merge failed: " in out and "changed since the command started" in out
    assert "dit" not in fakes.names()
