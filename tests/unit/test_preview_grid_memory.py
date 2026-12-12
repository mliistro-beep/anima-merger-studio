"""The memory of a grid: the latents kept on the CPU count in the RAM, and the command that
starts the script for the heaviest cell."""

import json
from pathlib import Path

from anima_merger.cli_generate_merge import memory_with_merge_advice
from anima_merger.preview.grid_command import (
    GRID_SCRIPT_MODULE,
    SHEET_SCRIPT_MODULE,
    grid_launch,
    sheet_launch,
)
from anima_merger.preview.grid_estimate import latents_mib
from anima_merger.preview.memory_plan import memory_plan
from anima_merger.preview.request import GenerationRequest, MergeUse, generation_request
from anima_merger.runtime.paths import RuntimePaths


def request(**more: object) -> GenerationRequest:
    values = {"checkpoint": Path("/m/a.safetensors"), "blocks": 28, "prompt": "p"}
    return generation_request({**values, **more})


def test_the_latents_of_the_cells_are_counted_in_mebibytes_rounded_up() -> None:
    assert latents_mib(request(), 100) == 50
    assert latents_mib(request(width=256, height=256), 1) == 1


def test_extra_ram_is_added_to_the_need_of_the_profile() -> None:
    plain = memory_plan(request(), 11000, 20000)
    more = memory_plan(request(), 11000, 20000, extra_ram_mib=300)

    assert plain.need is not None and more.need is not None
    assert more.need.ram_mib == plain.need.ram_mib + 300
    assert more.need.vram_mib == plain.need.vram_mib


def test_extra_ram_can_make_a_profile_not_fit() -> None:
    plain = memory_plan(request(), 11000, 5300)
    more = memory_plan(request(), 11000, 5300, extra_ram_mib=2000)

    assert plain.problem is None and more.problem is not None


def test_a_merge_is_not_blamed_for_the_ram_the_latents_need() -> None:
    sources = (Path("/m/a.safetensors"), Path("/m/b.safetensors"))
    use = MergeUse(sources=sources, method="weighted_sum", weights="global=1")
    merged = request(merge=use)
    for gpu, ram in ((11000, 4150 + 1024 + 100), (4000, 6400 + 1024 + 100)):
        memory = memory_plan(merged, gpu, ram, extra_ram_mib=500)

        advised = memory_with_merge_advice(merged, memory, gpu, ram, extra_ram_mib=500)

        assert memory.problem is not None and advised == memory


def test_the_grid_command_gives_the_job_the_models_and_the_profiles_of_the_heaviest_cell(
    tmp_path: Path,
) -> None:
    paths = RuntimePaths(tmp_path / "data", "linux")

    launch = grid_launch(
        paths,
        request(blocks=40),
        job=tmp_path / "work" / "grid-1.json",
        text_encoder=Path("/t/enc.safetensors"),
        vae=Path("/t/vae.safetensors"),
        extra_ram_mib=7,
        gpu_index=1,
    )

    args = launch.arguments
    assert args[:3] == ("-I", "-u", "-B") and GRID_SCRIPT_MODULE in args
    assert args[args.index("--grid_job") + 1] == str(tmp_path / "work" / "grid-1.json")
    assert args[args.index("--qwen3") + 1] == "/t/enc.safetensors"
    assert args[args.index("--sd_scripts") + 1] == str(paths.sd_scripts_dir)
    profiles = json.loads(args[args.index("--profiles") + 1])
    standard = next(p for p in profiles if p["name"] == "standard")
    assert standard["ram_mib"] == 4150 + 7
    assert standard["cpu_ram_mib"] == 4150 + round(4050 * 40 / 28) - 4050 + 7
    assert launch.env["CUDA_VISIBLE_DEVICES"] == "1"
    assert launch.program == paths.venv_python
    assert "--prompt" not in " ".join(args)


def test_the_sheet_command_runs_the_light_script_with_the_sheet_job_and_nothing_else(
    tmp_path: Path,
) -> None:
    paths = RuntimePaths(tmp_path / "data", "linux")

    launch = sheet_launch(paths, tmp_path / "work" / "grid-2.json")

    job = str(tmp_path / "work" / "grid-2.json")
    assert launch.arguments == ("-I", "-u", "-B", "-m", SHEET_SCRIPT_MODULE, "--sheet_job", job)
    assert launch.program == paths.venv_python and launch.working_dir == paths.root
    assert dict(launch.env) == {}
    assert "torch" not in SHEET_SCRIPT_MODULE and SHEET_SCRIPT_MODULE.endswith("make_sheet")
