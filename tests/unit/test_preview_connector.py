"""Previews with the Semantic Connector (Anima-3.8B v1.1) are refused, on the command line."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.cli_generate_plan import Hooks
from anima_merger.core.arch import detect_anima
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.preview.connector import ConnectorNotSupported, refuse_connector
from anima_merger.preview.merge_build import build_merge_request
from anima_merger.preview.request import merge_use
from tests.unit import safety_helpers
from tests.unit.generate_helpers import (
    FREE_GPU_MIB,
    FREE_RAM_MIB,
    NOW,
    link_models,
    lora,
    make_home,
    use_spawner,
)

REASON = "has the Semantic Connector (Anima-3.8B v1.1)"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    hooks = Hooks(lambda: NOW, lambda index: FREE_GPU_MIB, lambda: FREE_RAM_MIB)
    monkeypatch.setattr("anima_merger.cli_grid._HOOKS", hooks)  # blocks and explore use it too
    return home


def model_file(folder: Path, name: str, *, connector: bool) -> Path:
    return safety_helpers.checkpoint(folder, 52, name=name, connector=connector).header.path


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = main(list(argv))
    return code, capsys.readouterr().err


def test_only_a_model_with_the_connector_is_refused(tmp_path: Path) -> None:
    plain = model_file(tmp_path, "plain.safetensors", connector=False)
    v11 = model_file(tmp_path, "v11.safetensors", connector=True)

    refuse_connector(detect_anima(read_header(plain)))
    with pytest.raises(ConnectorNotSupported) as caught:
        refuse_connector(detect_anima(read_header(v11)))

    assert isinstance(caught.value, AnimaMergerError)
    text = str(caught.value)
    assert "v11.safetensors" in text and REASON in text
    assert "Qwen3.5 4B" in text  # why
    assert "Anima-3.8B without the connector" in text and "ComfyUI or Forge" in text  # what to do


def test_a_merge_is_refused_only_when_model_a_has_the_connector(tmp_path: Path) -> None:
    plain = model_file(tmp_path, "plain.safetensors", connector=False)
    v11 = model_file(tmp_path, "v11.safetensors", connector=True)
    values = {"method": "weighted_sum", "weights": "global=0.5"}

    model, _ = build_merge_request(merge_use({"sources": (plain, v11), **values}))

    assert model.path == plain
    with pytest.raises(ConnectorNotSupported, match="v11"):
        build_merge_request(merge_use({"sources": (v11, plain), **values}))


@pytest.mark.parametrize("check", [(), ("--check",)])
def test_generate_stops_before_anything_starts(
    home: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    check: tuple[str, ...],
) -> None:
    spawner = use_spawner(monkeypatch)
    v11 = model_file(home, "v11.safetensors", connector=True)

    code, err = run(capsys, "generate", "--model", str(v11), "--prompt", "p", *check)

    assert code == 1
    assert REASON in err
    assert spawner.launches == []


def test_generate_takes_the_same_generation_without_the_connector(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = model_file(home, "plain.safetensors", connector=False)

    code, err = run(capsys, "generate", "--model", str(plain), "--prompt", "p", "--check")

    assert (code, err) == (0, "")


def test_a_grid_names_the_model_of_the_axis(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plain = model_file(home, "plain.safetensors", connector=False)
    v11 = model_file(home, "v11.safetensors", connector=True)

    code, err = run(
        capsys, "grid", "--model", str(plain), "--prompt", "p", "--x", f"model={plain},{v11}",
        "--check",
    )  # fmt: skip

    assert code == 1
    assert "The model v11.safetensors of the model axis cannot be used" in err
    assert REASON in err


def test_blocks_and_explore_refuse_it_too(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plain = model_file(home, "plain.safetensors", connector=False)
    v11 = model_file(home, "v11.safetensors", connector=True)
    style = lora(home, blocks=52)

    blocks = run(
        capsys, "blocks", "--model", str(v11), "--lora", str(style), "--prompt", "p", "--check"
    )
    explore = run(capsys, "explore", "--merge", str(v11), str(plain), "--prompt", "p", "--check")

    assert blocks[0] == 1 and REASON in blocks[1]
    assert explore[0] == 1 and REASON in explore[1]


def test_explore_takes_the_connector_in_another_model_than_a(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = model_file(home, "plain.safetensors", connector=False)
    v11 = model_file(home, "v11.safetensors", connector=True)

    code, err = run(capsys, "explore", "--merge", str(plain), str(v11), "--prompt", "p", "--check")

    assert code == 0, err
    assert "it is dropped and the output has no connector" in err


def test_a_queue_of_grids_names_the_line_that_is_refused(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v11 = model_file(home, "v11.safetensors", connector=True)
    queue = home / "queue.txt"
    queue.write_text(
        f"--model {v11} --prompt p --x seed=1,2 --out {home / 'a'}\n", encoding="utf-8"
    )

    code, err = run(capsys, "grid", "--queue", str(queue))

    assert code == 1
    assert "line 1" in err and REASON in err
