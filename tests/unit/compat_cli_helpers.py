"""Helpers of the `compat` command tests: tiny LoRAs with known relations and a runner."""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.cli import main
from tests.synthetic import TINY_DIMS, LoraModule, write_lora
from tests.unit.compat_helpers import FactorFn, Factors, factors_lora, random_fn


def run_compat(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    """Run `anima-merger compat ...` in process; (exit code, stdout, stderr)."""
    code = main(["compat", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def block_of(module: LoraModule) -> int:
    return int(module.path.split(".")[1])


def collide_in(blocks: range, seed: int = 1) -> tuple[FactorFn, FactorFn]:
    """(A, B): B equals A inside `blocks` and is unrelated elsewhere."""
    same, other = random_fn(seed), random_fn(seed + 100)

    def b(module: LoraModule) -> Factors:
        return (same if block_of(module) in blocks else other)(module)

    return same, b


def lora_pair_same(folder: Path) -> tuple[Path, Path]:
    """Two LoRAs with identical updates: cosine 1, strength ratio 2 (red)."""
    return (
        factors_lora(folder, "one.safetensors", random_fn(1)),
        factors_lora(folder, "two.safetensors", random_fn(1)),
    )


def lora_pair_partial(folder: Path) -> tuple[Path, Path]:
    """Two LoRAs that are the same in blocks 14-18 and unrelated elsewhere: they collide there,
    and their total cosine is far below the limit of the conflict fix."""
    fn_a, fn_b = collide_in(range(14, 19))
    return (
        factors_lora(folder, "one.safetensors", fn_a),
        factors_lora(folder, "two.safetensors", fn_b),
    )


def lora_pair_unrelated(folder: Path) -> tuple[Path, Path]:
    """Two LoRAs with unrelated random updates: green."""
    return (
        factors_lora(folder, "one.safetensors", random_fn(1)),
        factors_lora(folder, "two.safetensors", random_fn(2)),
    )


def tagged_metadata(tag: str, count: int = 50) -> dict[str, str]:
    """Training metadata whose tag is in every caption: with the tag in the file name it is a
    likely trigger word."""
    return {
        "ss_tag_frequency": json.dumps({"10_x": {tag: count, "1girl": count}}),
        "ss_dataset_dirs": json.dumps({"10_x": {"n_repeats": 10, "img_count": count}}),
    }


def wider_lora(folder: Path, name: str) -> Path:
    """A LoRA made for a model with other sizes than the synthetic default."""
    return write_lora(
        folder / name, blocks=28, values="random", seed=2, dims=replace(TINY_DIMS, hidden=16)
    )


def section(out: str, title: str) -> list[str]:
    """The lines from the one that starts with `title` up to the next line that is not indented."""
    lines = out.splitlines()
    assert any(line.startswith(title) for line in lines), f"no section {title!r} in:\n{out}"
    start = next(i for i, line in enumerate(lines) if line.startswith(title))
    taken = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith(" "):
            break
        taken.append(line)
    return taken


def cells(line: str) -> list[str]:
    """The cells of a table row: columns are separated by two spaces or more."""
    return re.split(r"\s{2,}", line.strip())
