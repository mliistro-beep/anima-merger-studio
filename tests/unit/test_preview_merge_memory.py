"""The memory cost of merging while the DiT loads."""

from pathlib import Path

import pytest

from anima_merger.preview.command import generation_launch
from anima_merger.preview.memory_plan import memory_plan
from anima_merger.preview.request import GenerationRequest, MergeUse
from anima_merger.preview.vram_profile import (
    BASE_BLOCKS,
    MERGE_RAM_MIB,
    PROFILES,
    merge_ram_mib,
    ram_mib,
)
from anima_merger.runtime.paths import RuntimePaths

A = Path("/models/a.safetensors")
B = Path("/models/b.safetensors")
USE = MergeUse(sources=(A, B), method="weighted_sum", weights="global=0.5")


def request(blocks: int = 28, *, merge: MergeUse | None = USE) -> GenerationRequest:
    return GenerationRequest(checkpoint=A, blocks=blocks, prompt="p", merge=merge)


def test_the_cost_is_the_measured_one_at_28_blocks_and_in_proportion_after() -> None:
    assert MERGE_RAM_MIB == 1130  # 6.1 GB against 5.0 GB, M3.0
    assert merge_ram_mib(BASE_BLOCKS) == MERGE_RAM_MIB
    assert merge_ram_mib(40) == round(MERGE_RAM_MIB * 40 / 28)
    assert merge_ram_mib(52) == round(MERGE_RAM_MIB * 52 / 28)


def test_the_ram_of_a_profile_counts_the_merge_only_when_asked() -> None:
    standard = PROFILES[0]

    assert ram_mib(standard, 28) == 4150
    assert ram_mib(standard, 28, merging=True) == 4150 + MERGE_RAM_MIB
    assert ram_mib(standard, 40, merging=True) == ram_mib(standard, 40) + merge_ram_mib(40)


def test_the_plan_adds_the_merge_to_the_ram_it_needs() -> None:
    plain = memory_plan(request(merge=None), 11000, 16000)
    merged = memory_plan(request(), 11000, 16000)

    assert plain.need is not None and merged.need is not None
    assert merged.need.ram_mib == plain.need.ram_mib + MERGE_RAM_MIB
    assert merged.need.vram_mib == plain.need.vram_mib


def test_a_ram_that_fits_without_the_merge_may_not_fit_with_it() -> None:
    available = 4150 + 1024 + 100  # standard, the margin and a little more

    assert memory_plan(request(merge=None), 11000, available).problem is None
    assert memory_plan(request(), 11000, available).problem is not None


def test_the_script_is_given_the_ram_with_the_merge(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path, "linux")
    launch = generation_launch(
        paths, request(), text_encoder=A, vae=B, output=tmp_path / "x.png",
        merge_job=tmp_path / "work" / "merge-1.json",
    )  # fmt: skip
    plain = generation_launch(
        paths, request(merge=None), text_encoder=A, vae=B, output=tmp_path / "x.png"
    )

    def rams(arguments: tuple[str, ...]) -> list[int]:
        import json

        entries = json.loads(arguments[arguments.index("--profiles") + 1])
        return [entry["ram_mib"] for entry in entries]

    assert [m - p for m, p in zip(rams(launch.arguments), rams(plain.arguments), strict=True)] == [
        MERGE_RAM_MIB
    ] * len(rams(plain.arguments))
    at = launch.arguments.index("--merge_job")
    assert launch.arguments[at + 1] == str(tmp_path / "work" / "merge-1.json")
    assert "--merge_job" not in plain.arguments


def test_a_blocks_count_of_a_job_is_the_request_block_count() -> None:
    with pytest.raises(ValueError, match="at least"):
        merge_ram_mib(2)
