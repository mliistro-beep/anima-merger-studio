"""What the grid script does that needs neither a GPU nor sd-scripts."""

import json
from pathlib import Path

import pytest

from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.preview.grid_job import GridJob, GridJobCell, grid_job_of
from anima_merger.preview.grid_script import (
    cell_options,
    distinct_texts,
    lora_files,
    merge_job_for,
    parse_grid_options,
    parse_sheet_options,
    profile_for,
)
from anima_merger.preview.merge_job import MergeJobError
from anima_merger.preview.request import generation_request
from anima_merger.preview.script_run import Profile

A = Path("/m/a.safetensors")
B = Path("/m/b.safetensors")
PROFILE = Profile("block_swap", True, 26, False, 1024, 1024, 1, 1, 1)


def cell(number: int, **values: object) -> GridJobCell:
    request = generation_request({"checkpoint": A, "blocks": 28, "prompt": "a cat", **values})
    return GridJobCell(
        number=number,
        output=Path(f"/g/cell_{number:02d}.png"),
        request=request,
        png_parameters="parameters",
        png_settings="{}",
    )


def job_of(*cells: GridJobCell, stamps: tuple[Path, ...] = ()) -> GridJob:
    return grid_job_of(cells, total=len(cells), stamps=take_stamps(stamps))


def test_the_options_are_the_models_the_profiles_and_the_job() -> None:
    options = parse_grid_options(
        [
            "--sd_scripts",
            "/s",
            "--qwen3",
            "/q",
            "--vae",
            "/v",
            "--profiles",
            "[]",
            "--grid_job",
            "/w/grid-1.json",
        ]  # fmt: skip
    )

    assert (options.sd_scripts, options.qwen3, options.vae) == ("/s", "/q", "/v")
    assert options.grid_job == "/w/grid-1.json" and options.margin_mib > 0


def test_the_options_of_a_cell_are_the_ones_the_loader_and_the_sampler_read() -> None:
    base = parse_grid_options(
        [
            "--sd_scripts",
            "/s",
            "--qwen3",
            "/q",
            "--vae",
            "/v",
            "--profiles",
            "[]",
            "--grid_job",
            "/j",
        ]  # fmt: skip
    )
    one = cell(3, seed=9, steps=12, cfg=4.0, negative_prompt="bad",
               loras=[{"path": Path("/l/s.safetensors"), "strength": 0.5}])  # fmt: skip

    options = cell_options(base, job_of(one), one)

    assert options.dit == str(A) and options.blocks == 28 and options.qwen3 == "/q"
    assert (options.seed, options.steps, options.cfg, options.sampler) == (9, 12, 4.0, "er_sde")
    assert (options.prompt, options.negative_prompt) == ("a cat", "bad")
    assert options.loras == (("/l/s.safetensors", 0.5),)
    assert options.output == "/g/cell_03.png" and options.merge is None
    assert options.png_parameters == "parameters" and options.number == 3


def test_a_cell_with_a_block_scale_passes_the_scaling_of_its_lora_to_the_script() -> None:
    from anima_merger.preview.lora_block_scale import LoraBlockScaling

    lora = {"path": Path("/l/s.safetensors"), "strength": 0.5,
            "block_scale": {"blocks": (1, 2), "value": 0.0}}  # fmt: skip
    scaled, plain = cell(1, loras=[lora]), cell(2)
    base = parse_grid_options(
        [
            "--sd_scripts",
            "/s",
            "--qwen3",
            "/q",
            "--vae",
            "/v",
            "--profiles",
            "[]",
            "--grid_job",
            "/j",
        ]
    )

    assert cell_options(base, job_of(scaled), scaled).block_scalings == (
        LoraBlockScaling("/l/s.safetensors", (1, 2), 0.0, 28),
    )
    assert cell_options(base, job_of(plain), plain).block_scalings == ()


def test_a_merge_cell_has_the_job_of_its_merge_with_the_stamps_of_its_sources(
    tmp_path: Path,
) -> None:
    first, second = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    request = generation_request(
        {"checkpoint": first, "blocks": 28, "prompt": "p",
         "merge": {"sources": (first, second), "method": "weighted_sum", "weights": "global=0.5"}}
    )  # fmt: skip
    merged = GridJobCell(number=1, output=tmp_path / "c.png", request=request,
                         png_parameters="", png_settings="")  # fmt: skip
    job = job_of(merged, stamps=(second, first))

    made = merge_job_for(job, request)

    assert made is not None and made.sources == (first, second) and made.blocks == 28
    assert [s.size for s in made.stamps] == [3, 3]
    assert made.stamps[0].mtime_ns == take_stamps([first])[0].mtime_ns


def test_a_cell_without_a_merge_has_no_merge_job() -> None:
    one = cell(1)

    assert merge_job_for(job_of(one), one.request) is None


def test_a_merge_source_that_was_not_stamped_is_refused(tmp_path: Path) -> None:
    request = generation_request(
        {"checkpoint": A, "blocks": 28, "prompt": "p",
         "merge": {"sources": (A, B), "method": "weighted_sum", "weights": "global=0.5"}}
    )  # fmt: skip
    one = GridJobCell(number=1, output=tmp_path / "c.png", request=request,
                      png_parameters="", png_settings="")  # fmt: skip

    with pytest.raises(MergeJobError, match="not part of the grid"):
        merge_job_for(job_of(one), request)


def test_the_distinct_texts_come_once_in_the_order_they_are_met() -> None:
    cells = [cell(1), cell(2, negative_prompt="bad"), cell(3, prompt="a dog"), cell(4)]

    assert distinct_texts(cells) == ("a cat", "", "bad", "a dog")


def test_the_loras_are_listed_once_by_file() -> None:
    lora = Path("/l/s.safetensors")
    cells = [
        cell(1, loras=[{"path": lora, "strength": 0.5}]),
        cell(2, loras=[{"path": lora, "strength": 0.9}]),
    ]

    assert lora_files(cells) == (str(lora),)


def test_a_model_with_fewer_blocks_swaps_fewer_and_a_profile_without_swap_stays() -> None:
    assert profile_for(PROFILE, 40).blocks_to_swap == 38
    assert profile_for(PROFILE, 28).blocks_to_swap == 26
    standard = Profile("standard", False, 0, False, 1024, 1024, 1, 1, 1)
    assert profile_for(standard, 40) is standard
    assert json.dumps(profile_for(PROFILE, 3).blocks_to_swap) == "1"


def test_the_light_script_takes_only_the_sheet_job() -> None:
    options = parse_sheet_options(["--sheet_job", "/w/grid-3.json"])

    assert options.sheet_job == "/w/grid-3.json"
