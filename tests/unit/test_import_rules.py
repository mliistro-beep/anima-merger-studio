"""Import rules of the core: what may load torch, and nothing under src/ may load Qt."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "anima_merger"


def loaded_after(statement: str) -> set[str]:
    code = f"import sys; {statement}; print(' '.join(sorted(sys.modules)))"
    done = subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, f"{statement!r} failed: {done.stderr}"
    return set(done.stdout.split())


@pytest.mark.parametrize(
    "module",
    [
        "anima_merger.core.inspect",
        "anima_merger.core.lora_format",
        "anima_merger.core.arch",
        "anima_merger.core.io",
        "anima_merger.core.io_write",
        "anima_merger.core.io_tensor",
        "anima_merger.core.weights",
        "anima_merger.core.weights_text",
        "anima_merger.core.weights_presets",
        "anima_merger.core.safety",
        "anima_merger.core.recipe",
        "anima_merger.core.hashing",
        "anima_merger.core.merge_errors",
        "anima_merger.core.remap_errors",
        "anima_merger.core.remap_keys",
        "anima_merger.core.remap_stamp",
        "anima_merger.core.remap_weights",
        "anima_merger.core.remap_merge_map",
        "anima_merger.core.remap_lora_names",
        "anima_merger.core.remap_lora_text",
        "anima_merger.core.analyze",
        "anima_merger.core.analyze_types",
        "anima_merger.core.analyze_meta",
        "anima_merger.core.analyze_structure",
        "anima_merger.core.analyze_export",
        "anima_merger.core.lora_analysis_export",
        "anima_merger.core.analyze_compare_types",
        "anima_merger.core.turbo_sign",
        "anima_merger.core.safety_turbo",
        "anima_merger.core.lora_delta_errors",
        "anima_merger.core.lora_delta_shapes",
        "anima_merger.core.lora_delta_source",
        "anima_merger.core.lora_delta_index",
        "anima_merger.core.lora_delta_weight",
        "anima_merger.core.recipe_bake",
        "anima_merger.core.output_destination",
        "anima_merger.core.lora_apply_errors",
        "anima_merger.core.lora_merge_errors",
        "anima_merger.core.lora_rank_rules",
        "anima_merger.core.lora_findings",
        "anima_merger.core.recipe_lora_merge",
        "anima_merger.core.lora_extract_errors",
        "anima_merger.core.recipe_lora_extract",
        "anima_merger.cli_recipe_bake",
        "anima_merger.cli_recipe_lora_merge",
        "anima_merger.cli_recipe_lora_extract",
        "anima_merger.core.recipe_lora_fix",
        "anima_merger.core.lora_te_plan",
        "anima_merger.core.lora_setting",
        "anima_merger.core.lora_tag_frequency",
        "anima_merger.core.lora_training_dataset",
        "anima_merger.core.lora_training_info",
        "anima_merger.core.lora_tags",
        "anima_merger.core.lora_analysis_types",
        "anima_merger.core.lora_analysis_errors",
        "anima_merger.core.lora_analysis_header",
        "anima_merger.core.lora_analysis",
        "anima_merger.core.lora_analysis_views",
        "anima_merger.core.compat_errors",
        "anima_merger.core.compat_types",
        "anima_merger.core.compat_module",
        "anima_merger.core.compat_verdict",
        "anima_merger.core.compat_prompt",
        "anima_merger.core.compat_aggregate",
        "anima_merger.core.compat_advice",
        "anima_merger.core.compat_export",
        "anima_merger.cli_compat_help",
        "anima_merger.cli_compat_table",
        "anima_merger.cli_compat_blocks",
        "anima_merger.cli_compat_sum",
        "anima_merger.cli_compat_advice",
        "anima_merger.cli_compat_format",
        "anima_merger.cli_compat_csv",
        "anima_merger.cli_lora_groups",
        "anima_merger.cli_bake_help",
        "anima_merger.cli_lora_merge_parser",
        "anima_merger.cli_lora_merge_help",
        "anima_merger.cli_rank_options",
        "anima_merger.cli_lora_resize_parser",
        "anima_merger.cli_lora_resize_help",
        "anima_merger.cli_extract_parser",
        "anima_merger.cli_extract_help",
        "anima_merger.cli_parsers",
    ],
)
def test_light_modules_do_not_load_torch(module: str) -> None:
    assert "torch" not in loaded_after(f"import {module}")


@pytest.mark.parametrize(
    "module",
    [
        "anima_merger.core.precision",
        "anima_merger.core.lora_format.convert",
        "anima_merger.core.remap_write",
        "anima_merger.core.remap_lora",
        "anima_merger.core.remap_checkpoint",
        "anima_merger.core.lora_delta",
        "anima_merger.core.lora_te_split",
    ],
)
def test_the_conversions_load_torch_and_nothing_else_heavy(module: str) -> None:
    loaded = loaded_after(f"import {module}")
    assert "torch" in loaded
    assert not {"PySide6", "pydantic"} & loaded


def test_the_bake_loads_torch_and_the_recipe_models_but_not_qt() -> None:
    loaded = loaded_after("import anima_merger.core.lora_apply")
    assert {"torch", "pydantic"} <= loaded
    assert "PySide6" not in loaded


def test_the_lora_merge_loads_torch_and_the_recipe_models_but_not_qt() -> None:
    loaded = loaded_after("import anima_merger.core.lora_merge")
    assert {"torch", "pydantic"} <= loaded
    assert "PySide6" not in loaded


def test_the_lora_resize_loads_torch_and_the_recipe_models_but_not_qt() -> None:
    loaded = loaded_after("import anima_merger.core.lora_resize")
    assert {"torch", "pydantic"} <= loaded
    assert "PySide6" not in loaded


def test_the_lora_extract_loads_torch_and_the_recipe_models_but_not_qt() -> None:
    loaded = loaded_after("import anima_merger.core.lora_extract")
    assert {"torch", "pydantic"} <= loaded
    assert "PySide6" not in loaded


def test_the_compatibility_check_loads_torch_but_not_qt() -> None:
    loaded = loaded_after("import anima_merger.core.compat")
    assert "torch" in loaded
    assert "PySide6" not in loaded


def test_a_header_only_analysis_does_not_load_torch_but_reading_weights_does(
    tmp_path: Path,
) -> None:
    from tests.unit.analyze_helpers import write_model

    path = write_model(tmp_path / "m.safetensors")
    run = (
        "from anima_merger.core.analyze import analyze_checkpoint; "
        "from anima_merger.core.io import read_header; "
        f"h = read_header({str(path)!r}); analyze_checkpoint(h, read_weights={{}})"
    )
    assert "torch" not in loaded_after(run.format(False))
    assert "torch" in loaded_after(run.format(True))


def test_a_header_only_lora_analysis_does_not_load_torch_but_reading_weights_does(
    tmp_path: Path,
) -> None:
    from tests.unit.lora_analysis_helpers import header_of

    path = header_of(tmp_path, blocks=1).path
    run = (
        "from anima_merger.core.lora_analysis import analyze_lora; "
        "from anima_merger.core.io import read_header; "
        f"h = read_header({str(path)!r}); analyze_lora(h, read_weights={{}})"
    )
    assert "torch" not in loaded_after(run.format(False))
    assert "torch" in loaded_after(run.format(True))


def test_the_analyze_command_modules_do_not_load_torch_until_weights_are_read() -> None:
    for module in ("cli_analyze", "cli_analyze_lora", "cli_analyze_lora_format"):
        assert "torch" not in loaded_after(f"import anima_merger.{module}")


def test_importing_the_lora_format_package_does_not_import_the_conversion() -> None:
    assert "anima_merger.core.lora_format.convert" not in loaded_after(
        "import anima_merger.core.lora_format"
    )


def imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_no_module_of_the_core_imports_qt() -> None:
    # Only ui/ may import Qt (from M4 on); the core and the CLI never do.
    offenders = [
        str(path.relative_to(SRC))
        for path in (SRC / "core").rglob("*.py")
        if imported_roots(path) & {"PySide6", "PyQt5", "PyQt6", "shiboken6"}
    ]
    assert offenders == []


def test_only_the_ui_and_the_gui_start_import_qt() -> None:
    qt = {"PySide6", "PyQt5", "PyQt6", "shiboken6"}
    importers = {
        path.relative_to(SRC).as_posix() for path in SRC.rglob("*.py") if imported_roots(path) & qt
    }

    assert importers
    assert all(name == "main.py" or name.startswith("ui/") for name in importers), importers


def test_the_command_line_and_its_help_never_load_qt() -> None:
    # `anima-merger gui` imports main.py (and Qt) only when the command runs.
    loaded = loaded_after(
        "from anima_merger.cli import build_parsers; root = build_parsers()[0]; "
        "root.format_help(); root.parse_args(['gui'])"
    )

    assert "PySide6" not in loaded
    assert "anima_merger.main" not in loaded


def test_running_a_command_other_than_gui_does_not_load_qt(tmp_path: Path) -> None:
    from tests.unit.analyze_helpers import write_model

    path = write_model(tmp_path / "m.safetensors")

    loaded = loaded_after(f"from anima_merger.cli import main; main(['inspect', {str(path)!r}])")

    assert "PySide6" not in loaded


def test_only_the_expected_modules_import_torch_directly() -> None:
    importers = {
        str(path.relative_to(SRC)) for path in SRC.rglob("*.py") if "torch" in imported_roots(path)
    }
    assert importers == {
        "preview/samplers.py",
        "preview/merge_source.py",
        "runtime_scripts/generate.py",
        "runtime_scripts/generate_grid.py",
        "core/io_tensor_data.py",
        "core/precision.py",
        "core/methods.py",
        "core/merge_tensors.py",
        "core/lora_apply_rounding.py",
        "core/lora_apply_tensors.py",
        "core/blockmap/norms.py",
        "core/blockmap/info_out.py",
        "core/analyze_math.py",
        "core/analyze_scan.py",
        "core/analyze_compare.py",
        "core/lora_delta.py",
        "core/lora_merge_factors.py",
        "core/lora_merge_tensors.py",
        "core/lora_extract_factors.py",
        "core/lora_extract_tensors.py",
        "core/lora_analysis_weights.py",
        "core/compat_fix_math.py",
        "core/compat_fix_load.py",
        "core/compat_fix_correct.py",
        "core/compat_fix_guard.py",
        "core/compat_fix_measure.py",
        "core/compat_fix_tensors.py",
        "core/compat_measures.py",
        "core/compat_run.py",
    }


def test_parsing_a_bake_command_line_does_not_load_torch() -> None:
    run = (
        "from anima_merger import cli; "
        "cli._parse(['bake', 'c.safetensors', '--out', 'o.safetensors', '--lora', 'a.safetensors',"
        " '--strength', '0.5'])"
    )
    assert "torch" not in loaded_after(run)


def test_the_bake_command_module_is_imported_only_when_the_command_runs() -> None:
    assert "anima_merger.cli_bake" not in loaded_after("import anima_merger.cli")
    assert "torch" in loaded_after("import anima_merger.cli_bake")


def test_parsing_a_lora_merge_command_line_does_not_load_torch() -> None:
    run = (
        "from anima_merger import cli; "
        "cli._parse(['lora-merge', '--out', 'o.safetensors', '--lora', 'a.safetensors',"
        " '--strength', '0.5', '--mode', 'svd', '--rank', '8'])"
    )
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_the_lora_merge_command_module_is_imported_only_when_the_command_runs() -> None:
    assert "anima_merger.cli_lora_merge" not in loaded_after("import anima_merger.cli")
    assert "torch" in loaded_after("import anima_merger.cli_lora_merge")


def test_parsing_a_compat_command_line_does_not_load_torch() -> None:
    run = (
        "from anima_merger import cli; "
        "cli._parse(['compat', '--lora', 'a.safetensors', '--strength', '0.5', '--lora', "
        "'b.safetensors', '--weights', 'global=0.5', '--base', 'c.safetensors', '--all-pairs', "
        "'--json', 'r.json', '--csv', 'r.csv'])"
    )
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_the_compat_command_module_is_imported_only_when_the_command_runs() -> None:
    assert "anima_merger.cli_compat" not in loaded_after("import anima_merger.cli")
    assert "torch" in loaded_after("import anima_merger.cli_compat")


def test_parsing_a_lora_resize_command_line_does_not_load_torch() -> None:
    run = (
        "from anima_merger import cli; "
        "cli._parse(['lora-resize', 'a.safetensors', '--out', 'o.safetensors',"
        " '--rank-method', 'sv_fro', '--rank-param', '0.95', '--csv', 't.csv'])"
    )
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_the_lora_resize_command_module_is_imported_only_when_the_command_runs() -> None:
    assert "anima_merger.cli_lora_resize" not in loaded_after("import anima_merger.cli")
    assert "torch" in loaded_after("import anima_merger.cli_lora_resize")


def test_parsing_an_extract_command_line_does_not_load_torch() -> None:
    run = (
        "from anima_merger import cli; "
        "cli._parse(['extract', '--base', 'a.safetensors', '--tuned', 'b.safetensors',"
        " '--out', 'o.safetensors', '--rank-method', 'sv_fro', '--rank-param', '0.95',"
        " '--include', 'adaln,llm_adapter', '--csv', 't.csv'])"
    )
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_the_extract_command_module_is_imported_only_when_the_command_runs() -> None:
    assert "anima_merger.cli_extract" not in loaded_after("import anima_merger.cli")
    assert "torch" in loaded_after("import anima_merger.cli_extract")


def test_parsing_a_generate_command_line_with_a_merge_does_not_load_torch() -> None:
    run = (
        "from anima_merger import cli; "
        "cli._parse(['generate', '--merge', 'a.safetensors', 'b.safetensors', "
        "'--prompt', 'a cat', '--method', 'slerp', '--preset', 'ramp_up', '--low', '0.2', "
        "'--high', '0.9', '--new-blocks', 'from_source'])"
    )
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_building_the_help_of_generate_does_not_load_torch() -> None:
    run = "from anima_merger.cli_generate_help import generate_description; generate_description()"
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_the_merge_modules_of_generate_are_imported_only_when_the_command_runs() -> None:
    loaded = loaded_after("import anima_merger.cli")
    assert "anima_merger.preview.merge_source" not in loaded
    assert "anima_merger.cli_generate_merge" not in loaded


def test_parsing_a_grid_command_line_does_not_load_torch_or_pydantic() -> None:
    run = (
        "from anima_merger import cli; "
        "cli._parse(['grid', '--merge', 'a.safetensors', 'b.safetensors', '--prompt', 'a cat', "
        "'--x', 'weight=0.2,0.8', '--y', 'seed=1,2', '--z', 'method=weighted_sum,slerp'])"
    )
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_building_the_help_of_grid_does_not_load_torch() -> None:
    run = "from anima_merger.cli_grid_help import grid_description; grid_description()"
    loaded = loaded_after(run)
    assert "torch" not in loaded and "pydantic" not in loaded


def test_the_modules_that_run_a_grid_are_imported_only_when_the_command_runs() -> None:
    loaded = loaded_after("import anima_merger.cli")
    assert "anima_merger.cli_grid" not in loaded
    assert "anima_merger.preview.grid_cells" not in loaded
    assert "anima_merger.preview.grid_job" not in loaded


def test_only_the_scripts_of_the_runtime_import_pillow() -> None:
    importers = {
        str(path.relative_to(SRC)) for path in SRC.rglob("*.py") if "PIL" in imported_roots(path)
    }
    # generate.py is the single-image script; the others are lazy imports of the sheets, which
    # live in runtime_scripts too (the app side draws nothing)
    assert importers == {"runtime_scripts/generate.py", "runtime_scripts/sheet_draw.py"}


@pytest.mark.parametrize(
    "module",
    [
        "anima_merger.preview.grid_sheet",
        "anima_merger.preview.grid_sheet_job",
        "anima_merger.preview.grid_sheet_layout",
        "anima_merger.preview.grid_sheet_files",
        "anima_merger.preview.grid_queue",
        "anima_merger.runtime_scripts.make_sheet",
        "anima_merger.runtime_scripts.sheet_draw",
    ],
)
def test_the_sheet_and_queue_modules_load_neither_torch_nor_pillow(module: str) -> None:
    loaded = loaded_after(f"import {module}")

    assert "torch" not in loaded and "PIL" not in loaded and "PySide6" not in loaded


@pytest.mark.parametrize(
    "module",
    ["anima_merger.cli_grid_sheet", "anima_merger.cli_grid_queue", "anima_merger.cli_grid"],
)
def test_the_commands_of_the_grid_never_load_pillow(module: str) -> None:
    # they may load torch (the checks of a merge read the weights' format), never Pillow: the
    # sheets are drawn by the script of the runtime
    loaded = loaded_after(f"import {module}")

    assert "PIL" not in loaded and "PySide6" not in loaded


def test_parsing_a_grid_queue_command_line_does_not_load_torch_or_pydantic() -> None:
    run = (
        "from anima_merger import cli; cli._parse(['grid', '--queue', 'a.txt', 'b.txt', '--check'])"
    )
    loaded = loaded_after(run)

    assert "torch" not in loaded and "pydantic" not in loaded
    assert "anima_merger.cli_grid_queue" not in loaded
