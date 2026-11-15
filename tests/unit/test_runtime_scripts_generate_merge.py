"""The generation script with a temporary merge: the job file, the hook on the loading of the
DiT, the MERGE lines and the errors, with fake sd-scripts modules (no GPU, no Pillow)."""

import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.io_tensor_data import open_tensors
from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.core.precision import Precision
from anima_merger.preview.merge_job import create_job_file, merge_job_of, stamps_of
from anima_merger.preview.request import MergeUse
from anima_merger.preview.script_run import Profile, parse_options
from anima_merger.runtime_scripts import generate
from tests.unit.merge_helpers import ckpt, merge
from tests.unit.test_runtime_scripts_generate import PROFILE, arguments

DEVICE = torch.device("cpu")
PROFILE_OBJECT = Profile(**{**PROFILE})  # type: ignore[arg-type]


def job_of(paths: list[Path], **more: object):  # type: ignore[no-untyped-def]
    values: dict[str, object] = {"weights": "global=0.3"} | more
    use = MergeUse(sources=tuple(paths), method="weighted_sum", **values)  # type: ignore[arg-type]
    return merge_job_of(use, blocks=28, stamps=stamps_of(take_stamps(paths)))


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, "a.safetensors", seed=1), ckpt(tmp_path, "b.safetensors", seed=2)]


class OriginalOpen:
    """What sd-scripts' reader would be: it must never be asked for the file of the merge."""

    opened: list[str] = []

    def __init__(self, filename: str, **kwargs: Any) -> None:
        self.opened.append(filename)


def original_split(path: str) -> list[str] | None:
    """What sd-scripts' function would answer for a file named like a part of a split model."""
    return [f"{path}.part"] if "-of-" in path else None


def fake_library(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    OriginalOpen.opened = []
    utils = types.ModuleType("library.lora_utils")
    utils.MemoryEfficientSafeOpen = OriginalOpen  # type: ignore[attr-defined]
    utils.get_split_weight_filenames = original_split  # type: ignore[attr-defined]
    models = types.ModuleType("library.anima_models")
    models.Anima = lambda **config: config  # type: ignore[attr-defined]
    library = types.ModuleType("library")
    library.lora_utils = utils  # type: ignore[attr-defined]
    library.anima_models = models  # type: ignore[attr-defined]
    for name, module in (
        ("library", library),
        ("library.lora_utils", utils),
        ("library.anima_models", models),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return utils


def options_for(tmp_path: Path, *more: str) -> Any:
    return parse_options(
        arguments(json.dumps([PROFILE]), "--output", str(tmp_path / "x.png"), *more)[1:]
    )


def test_the_script_takes_the_path_of_the_job_and_has_none_by_default(tmp_path: Path) -> None:
    assert options_for(tmp_path).merge_job is None
    assert options_for(tmp_path).merge is None
    assert options_for(tmp_path, "--merge_job", "/w/merge-1.json").merge_job == "/w/merge-1.json"


def test_without_a_job_the_loader_of_sd_scripts_is_left_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    utils = fake_library(monkeypatch)

    with generate._merged_weights(None, "/m/a.safetensors"):
        assert utils.MemoryEfficientSafeOpen is OriginalOpen


def test_while_the_dit_loads_the_file_of_a_is_the_merge_and_other_files_are_as_read(
    monkeypatch: pytest.MonkeyPatch, pair: list[Path]
) -> None:
    utils = fake_library(monkeypatch)
    job = job_of(pair)

    with generate._merged_weights(job, str(pair[0])):
        merged = utils.MemoryEfficientSafeOpen(str(pair[0]), disable_numpy_memmap=False)
        other = utils.MemoryEfficientSafeOpen("/m/other.safetensors")
        assert merged.keys() and isinstance(other, OriginalOpen)
        merged.__exit__(RuntimeError, RuntimeError(), None)

    assert utils.MemoryEfficientSafeOpen is OriginalOpen
    assert OriginalOpen.opened == ["/m/other.safetensors"]


def test_the_hook_restores_the_loader_when_the_load_fails(
    monkeypatch: pytest.MonkeyPatch, pair: list[Path]
) -> None:
    utils = fake_library(monkeypatch)

    with pytest.raises(RuntimeError), generate._merged_weights(job_of(pair), str(pair[0])):
        raise RuntimeError("load failed")

    assert utils.MemoryEfficientSafeOpen is OriginalOpen


def fake_ami() -> Any:
    """load_dit_model as sd-scripts does it: open the file of the DiT, read every tensor."""

    def load_dit_model(args: Any, device: Any, dtype: Any) -> dict[str, torch.Tensor]:
        from library import lora_utils  # type: ignore[import-not-found]

        with lora_utils.MemoryEfficientSafeOpen(args.dit, disable_numpy_memmap=False) as handle:
            return {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118

    return types.SimpleNamespace(load_dit_model=load_dit_model, load_file=lambda path: {})


def test_the_dit_that_loads_is_the_merge_that_merge_checkpoints_writes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    pair: list[Path],
) -> None:
    fake_library(monkeypatch)
    options = options_for(tmp_path, "--dit", str(pair[0]))
    options.merge = job_of(pair)
    options.blocks = 28
    profile = PROFILE_OBJECT

    loaded = generate._load_dit(
        fake_ami(), types.SimpleNamespace(dit=str(pair[0])), options, profile, DEVICE
    )

    _, dest = merge(tmp_path, pair, precision=Precision.BF16, glob=0.3)
    header = read_header(dest)
    with open_tensors(header) as reader:
        for key in header.tensors:
            assert torch.equal(loaded[key].float(), reader.read(key)), key
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith("MERGE: ") for line in lines)
    done, total = lines[-1].removeprefix("MERGE: ").split("/")
    assert done == total


def test_a_source_that_changed_during_the_load_ends_the_load_with_file_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pair: list[Path]
) -> None:
    import os

    fake_library(monkeypatch)
    options = options_for(tmp_path, "--dit", str(pair[0]))
    options.merge = job_of(pair)

    def load_then_touch(args: Any, device: Any, dtype: Any) -> Any:
        from library import lora_utils

        with lora_utils.MemoryEfficientSafeOpen(args.dit) as handle:
            result = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118
            info = pair[1].stat()
            os.utime(pair[1], ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))
        return result

    ami = types.SimpleNamespace(load_dit_model=load_then_touch, load_file=lambda path: {})

    with pytest.raises(FileChanged):
        generate._load_dit(
            ami,
            types.SimpleNamespace(dit=str(pair[0])),
            options,
            PROFILE_OBJECT,
            DEVICE,
        )


def run_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *more: str, dit: str | None = None
) -> int:
    argv = arguments(json.dumps([PROFILE]), "--output", str(tmp_path / "new.png"), *more)
    if dit is not None:
        argv[argv.index("--dit") + 1] = dit
    monkeypatch.setattr(sys, "argv", argv)
    return generate.main()


def test_a_job_file_that_cannot_be_read_is_an_error_line_before_sd_scripts_is_loaded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code = run_main(monkeypatch, tmp_path, "--merge_job", str(tmp_path / "none.json"))

    assert code == 1
    out = capsys.readouterr().out
    assert out.startswith("ERROR: ") and "merge request" in out and out.count("\n") == 1
    assert "anima_minimal_inference" not in sys.modules


def test_a_job_for_another_checkpoint_than_the_one_given_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    pair: list[Path],
) -> None:
    path = create_job_file(tmp_path / "work", job_of(pair))

    code = run_main(monkeypatch, tmp_path, "--merge_job", str(path), dit="/m/other.safetensors")

    assert code == 1
    assert "does not match" in capsys.readouterr().out


def test_a_job_for_another_block_count_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    pair: list[Path],
) -> None:
    path = create_job_file(tmp_path / "work", job_of(pair))  # 28 blocks; the script is told 40

    code = run_main(monkeypatch, tmp_path, "--merge_job", str(path), dit=str(pair[0]))

    assert code == 1
    assert "does not match" in capsys.readouterr().out


def run_with_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pair: list[Path], error: BaseException
) -> int:
    monkeypatch.setitem(sys.modules, "anima_minimal_inference", types.ModuleType("fake"))
    monkeypatch.setattr(sys, "path", list(sys.path))

    def failing(_ami: Any, options: Any, _profiles: Any) -> int:
        assert options.merge is not None and options.merge.sources == tuple(pair)
        raise error

    monkeypatch.setattr(generate, "run", failing)
    path = create_job_file(tmp_path / "work", job_of(pair))
    argv = arguments(json.dumps([PROFILE]), "--output", str(tmp_path / "new.png"))
    argv[argv.index("--dit") + 1] = str(pair[0])
    argv[argv.index("--blocks") + 1] = "28"
    monkeypatch.setattr(sys, "argv", [*argv, "--merge_job", str(path)])
    return generate.main()


def test_a_source_that_changed_is_an_error_line_that_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    pair: list[Path],
) -> None:
    code = run_with_job(monkeypatch, tmp_path, pair, FileChanged(pair[1]))

    assert code == 1
    out = capsys.readouterr().out
    assert out.startswith("ERROR: The temporary merge failed: ")
    assert "changed while it was being read" in out and out.count("\n") == 1


def test_any_other_error_of_the_core_is_an_error_line_too(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    pair: list[Path],
) -> None:
    from anima_merger.preview.merge_source import MergeSourceError

    code = run_with_job(monkeypatch, tmp_path, pair, MergeSourceError("bad\n" + "x" * 2000))

    assert code == 1
    out = capsys.readouterr().out
    assert out.startswith("ERROR: The temporary merge failed: bad xxx") and len(out) < 700


def opening_ami(times: int) -> Any:
    """A load_dit_model that opens the file of the DiT `times` times, and reads it each time."""

    def load_dit_model(args: Any, device: Any, dtype: Any) -> dict[str, torch.Tensor]:
        from library import lora_utils

        result: dict[str, torch.Tensor] = {}
        for _ in range(times):
            with lora_utils.MemoryEfficientSafeOpen(args.dit) as handle:
                result = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118
        return result

    return types.SimpleNamespace(load_dit_model=load_dit_model, load_file=lambda path: {})


@pytest.mark.parametrize("times", [0, 2])
def test_a_load_that_does_not_read_the_merge_exactly_once_is_an_error_not_plain_a(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pair: list[Path], times: int
) -> None:
    from anima_merger.preview.merge_source import MergeSourceError

    fake_library(monkeypatch)
    options = options_for(tmp_path, "--dit", str(pair[0]))
    options.merge = job_of(pair)

    with pytest.raises(MergeSourceError) as caught:
        generate._load_dit(
            opening_ami(times),
            types.SimpleNamespace(dit=str(pair[0])),
            options,
            PROFILE_OBJECT,
            DEVICE,
        )

    text = str(caught.value)
    assert "not applied" in text and "No image was made" in text
    assert "anima-merger setup --check" in text and "--model" in text


def test_a_load_that_fails_is_not_hidden_by_the_check_of_the_count(
    monkeypatch: pytest.MonkeyPatch, pair: list[Path]
) -> None:
    fake_library(monkeypatch)

    with (
        pytest.raises(RuntimeError, match="boom"),
        generate._merged_weights(job_of(pair), str(pair[0])),
    ):
        raise RuntimeError("boom")


def test_while_the_dit_loads_the_file_of_a_is_never_expanded_as_a_split_model(
    monkeypatch: pytest.MonkeyPatch, pair: list[Path]
) -> None:
    utils = fake_library(monkeypatch)
    dit = "/m/model-00001-of-00002.safetensors"
    other = "/m/lora-00001-of-00002.safetensors"
    handle = None

    with generate._merged_weights(job_of(pair), dit):
        assert utils.get_split_weight_filenames(dit) is None
        assert utils.get_split_weight_filenames(other) == [f"{other}.part"]
        assert utils.get_split_weight_filenames("/m/plain.safetensors") is None
        handle = utils.MemoryEfficientSafeOpen(dit)
        handle.__exit__(RuntimeError, RuntimeError(), None)

    assert utils.get_split_weight_filenames is original_split


def test_the_split_check_is_restored_when_the_load_fails(
    monkeypatch: pytest.MonkeyPatch, pair: list[Path]
) -> None:
    utils = fake_library(monkeypatch)

    with pytest.raises(RuntimeError), generate._merged_weights(job_of(pair), str(pair[0])):
        raise RuntimeError("load failed")

    assert utils.get_split_weight_filenames is original_split


def test_without_a_job_the_split_check_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    utils = fake_library(monkeypatch)

    with generate._merged_weights(None, "/m/a-00001-of-00002.safetensors"):
        assert utils.get_split_weight_filenames is original_split


def test_a_source_that_changed_since_the_start_is_found_before_anything_is_merged(
    monkeypatch: pytest.MonkeyPatch, pair: list[Path]
) -> None:
    from anima_merger.preview.merge_job import MergeJobError

    utils = fake_library(monkeypatch)
    job = job_of(pair)
    with pair[1].open("ab") as handle:
        handle.write(b"x")

    with pytest.raises(MergeJobError, match="b.safetensors.*changed since the command"):  # noqa: SIM117
        with generate._merged_weights(job, str(pair[0])):
            utils.MemoryEfficientSafeOpen(str(pair[0]))

    assert OriginalOpen.opened == []


def test_a_job_whose_source_changed_since_the_start_is_an_error_line_before_sd_scripts_loads(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    pair: list[Path],
) -> None:
    path = create_job_file(tmp_path / "work", job_of(pair))
    info = pair[0].stat()
    os.utime(pair[0], ns=(info.st_atime_ns, info.st_mtime_ns + 7_000_000_000))
    argv = arguments(json.dumps([PROFILE]), "--output", str(tmp_path / "new.png"))
    argv[argv.index("--dit") + 1] = str(pair[0])
    argv[argv.index("--blocks") + 1] = "28"
    monkeypatch.setattr(sys, "argv", [*argv, "--merge_job", str(path)])
    sys.modules.pop("anima_minimal_inference", None)

    code = generate.main()

    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith("ERROR: ") and "a.safetensors" in out
    assert "changed since the command started" in out and "Run the command again" in out
    assert out.count("\n") == 1 and "anima_minimal_inference" not in sys.modules


def run_without_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: BaseException) -> int:
    monkeypatch.setitem(sys.modules, "anima_minimal_inference", types.ModuleType("fake"))
    monkeypatch.setattr(sys, "path", list(sys.path))

    def failing(_ami: Any, options: Any, _profiles: Any) -> int:
        assert options.merge is None
        raise error

    monkeypatch.setattr(generate, "run", failing)
    argv = arguments(json.dumps([PROFILE]), "--output", str(tmp_path / "new.png"))
    monkeypatch.setattr(sys, "argv", argv)
    return generate.main()


def test_without_a_merge_an_error_of_the_core_does_not_blame_the_temporary_merge(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from anima_merger.core.errors import AnimaMergerError

    code = run_without_job(monkeypatch, tmp_path, AnimaMergerError("bad thing"))

    out = capsys.readouterr().out
    assert code == 1
    assert out == "ERROR: The generation failed: bad thing\n"
    assert "temporary merge" not in out


def test_the_ram_that_runs_out_during_the_merge_says_how_to_save_the_merged_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    pair: list[Path],
) -> None:
    code = run_with_job(monkeypatch, tmp_path, pair, MemoryError())

    out = capsys.readouterr().out
    assert code == 1 and out.count("\n") == 1
    assert out.startswith("ERROR: Not enough RAM for the temporary merge")
    assert "anima-merger merge ... --out FILE" in out and "--model" in out
    assert "the line printed above" in out


def test_the_ram_that_runs_out_without_a_merge_is_said_plainly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code = run_without_job(monkeypatch, tmp_path, MemoryError())

    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith("ERROR: Not enough RAM for the generation") and "merge" not in out


def test_the_text_of_a_job_error_is_cut_like_the_other_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from anima_merger.preview.merge_job import MergeJobError

    def refuse(_path: object) -> object:
        raise MergeJobError("bad\n" + "x" * 5000)

    monkeypatch.setattr(generate, "read_job_file", refuse)

    code = run_main(monkeypatch, tmp_path, "--merge_job", str(tmp_path / "j.json"))

    out = capsys.readouterr().out
    assert code == 1 and out.startswith("ERROR: bad xxx") and len(out) <= len("ERROR: ") + 601
