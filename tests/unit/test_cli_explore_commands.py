"""The central claim of `explore`: the printed command, read back by the real `merge` parser and
built the way `merge` builds its request, is the merge of the cell that was previewed."""

import shlex
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli import main
from anima_merger.cli_merge import _request as merge_request_of
from anima_merger.preview.explore_files import EXPLORE_FILE
from anima_merger.preview.explore_seeds import weight_seeds
from anima_merger.preview.merge_build import build_merge_request
from anima_merger.preview.request import merge_use
from tests.unit.generate_helpers import checkpoint, link_models, make_home
from tests.unit.grid_helpers import GridChild, use_grid

SEED = 31
COUNT = 3


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def command_lines(folder: Path) -> list[str]:
    text = (folder / EXPLORE_FILE).read_text(encoding="utf-8")
    return [line for line in text.splitlines()[1:] if not line.startswith("#")]


@pytest.mark.parametrize(
    ("method", "models", "new_blocks"),
    [
        ("weighted_sum", 2, "from_source"),
        ("weighted_sum", 2, "keep_a"),
        ("cosine_a", 2, "keep_a"),  # an automatic method: no weights are needed
        ("model_stock", 3, "from_source"),
    ],
)
def test_the_printed_line_builds_the_same_merge_as_the_cell(
    home: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    models: int,
    new_blocks: str,
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "run"
    sources = [str(checkpoint(home, f"m{n}.safetensors")) for n in range(models)]

    code = main(
        ["explore", "--merge", *sources, "--prompt", "p", "--method", method,
         "--new-blocks", new_blocks, "--low", "0.2", "--high", "0.9", "--count", str(COUNT),
         "--explore-seed", str(SEED), "--out", str(folder), "--no-hash"]
    )  # fmt: skip

    capsys.readouterr()
    assert code == 0
    child = spawner.children[0]
    assert isinstance(child, GridChild)
    uses = [
        merge_use({**m, "sources": tuple(Path(s) for s in m["sources"])})
        for m in (cell["request"]["merge"] for cell in child.job["cells"])
    ]
    lines = command_lines(folder)
    assert len(lines) == COUNT and [u.random_seed for u in uses] == list(weight_seeds(SEED, COUNT))
    for use, line in zip(uses, lines, strict=True):
        assert ("--new-blocks from_source" in line) == (new_blocks == "from_source")
        assert use.new_blocks == new_blocks
        words = shlex.split(line)
        args = cli._parse(words[1:])  # the real parser, with its checks
        printed, _ = merge_request_of(args)
        _, previewed = build_merge_request(use)
        assert printed.weights == previewed.weights
        assert (printed.method, printed.precision) == (previewed.method, previewed.precision)
        assert (printed.new_blocks, printed.seed) == (previewed.new_blocks, previewed.seed)
        assert [h.path for h in printed.inputs] == [h.path for h in previewed.inputs]
        assert [h.path for h in printed.inputs] == [Path(s) for s in sources]
