"""The options of `anima-merger merge` that shape the output: precision, prefix, new blocks."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_recipe
from tests.synthetic import PREFIX_AESTHETIC
from tests.unit.merge_helpers import ckpt


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _dtypes(path: Path) -> set[str]:
    return {info.dtype for info in read_header(path).tensors.values()}


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return (
        ckpt(tmp_path, "a.safetensors", seed=1, dtype="F32"),
        ckpt(tmp_path, "b.safetensors", seed=2, dtype="F32"),
    )


def test_precision_converts_the_output_and_the_echo_says_so(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "o.safetensors"
    code, out, _ = _run(
        capsys, *pair, "--out", dest, "--weights", "global=0.5", "--precision", "bf16"
    )
    assert code == 0 and "  Precision: bf16" in out
    assert "BF16" in _dtypes(dest) and "F32" not in _dtypes(dest)
    recipe = read_recipe(read_header(dest))
    assert recipe is not None and recipe.precision == "bf16"


def test_precision_keep_is_the_default_and_keeps_the_stored_type(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "o.safetensors"
    code, out, _ = _run(
        capsys, *pair, "--out", dest, "--weights", "global=0.5", "--precision", "keep"
    )
    assert code == 0 and "  Precision: keep" in out and "F32" in _dtypes(dest)


def test_fp8_warns_about_the_loss_and_still_merges(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "o.safetensors"
    code, out, err = _run(
        capsys, *pair, "--out", dest, "--weights", "global=0.5", "--precision", "fp8"
    )
    assert (code, err) == (0, "")
    assert any("fp8" in line for line in out.splitlines() if line.startswith("warning: "))
    assert dest.exists()


def test_the_output_prefix_is_net_by_default_and_a_keep_prefix_follows_a(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1, prefix=PREFIX_AESTHETIC)
    b = ckpt(tmp_path, "b.safetensors", seed=2, prefix=PREFIX_AESTHETIC)
    default, kept = tmp_path / "default.safetensors", tmp_path / "kept.safetensors"
    code, out, _ = _run(capsys, a, b, "--out", default, "--weights", "global=0.5")
    assert code == 0 and "  Output prefix: net." in out
    assert detect_anima(read_header(default)).prefix == "net."
    code, out, _ = _run(capsys, a, b, "--out", kept, "--weights", "global=0.5", "--keep-prefix")
    assert code == 0 and f"  Output prefix: kept from A ({PREFIX_AESTHETIC})" in out
    assert detect_anima(read_header(kept)).prefix == PREFIX_AESTHETIC


def test_the_sources_are_hashed_unless_no_hash_is_given(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    hashed, plain = tmp_path / "hashed.safetensors", tmp_path / "plain.safetensors"
    assert _run(capsys, *pair, "--out", hashed, "--weights", "global=0.5")[0] == 0
    code, out, _ = _run(capsys, *pair, "--out", plain, "--weights", "global=0.5", "--no-hash")
    assert code == 0
    recipe_hashed, recipe_plain = (read_recipe(read_header(p)) for p in (hashed, plain))
    assert recipe_hashed is not None and recipe_plain is not None
    assert all(source.sha256 is not None for source in recipe_hashed.sources)
    assert all(source.sha256 is None for source in recipe_plain.sources)


def test_new_blocks_from_source_is_recorded_and_its_warning_is_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    larger = ckpt(tmp_path, "big.safetensors", blocks=40, seed=1)
    smaller = ckpt(tmp_path, "small.safetensors", blocks=28, seed=2)
    dest = tmp_path / "o.safetensors"
    code, out, _ = _run(
        capsys, larger, smaller, "--out", dest, "--weights", "global=0.5",
        "--new-blocks", "from_source",
    )  # fmt: skip
    assert code == 0 and "  New blocks: from_source" in out
    assert any(line.startswith("warning: ") for line in out.splitlines())
    recipe = read_recipe(read_header(dest))
    assert recipe is not None and recipe.new_blocks == "from_source"


def test_an_unknown_new_blocks_mode_or_precision_is_a_usage_error(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    for extra in (["--new-blocks", "invent"], ["--precision", "int4"]):
        code, _, err = _run(capsys, *pair, "--out", tmp_path / "o", "--weights", "global=1", *extra)
        assert code == 2 and "invalid choice" in err
