Last updated: 2026-11-16

# Tests codemap - `tests/`

**Entry points:** `tests/conftest.py` (fixtures), `pyproject.toml` (`[tool.pytest.ini_options]`:
`testpaths = ["tests"]`, `addopts = "-ra --strict-markers"`, one registered marker).

## Counts (from `pytest --collect-only`, without `ANIMA_MERGER_TEST_MODELS`)

- 8,051 tests collected: 7,981 in `tests/unit/`, 70 in `tests/integration/`.
- `tests/**/test_*.py`: 376 files, 74,936 lines (354 unit, 22 integration).
- `tests/e2e/` does not exist; no test uses Qt or pytest-qt.
- Decorators: 663 `parametrize`, 5 `skipif`, 22 module-level `pytestmark = integration`.

## Layout

```
tests/
├── conftest.py              fixtures: real_models_dirs (ANIMA_MERGER_TEST_MODELS)
├── __init__.py
├── real_files.py            classify real files from their headers (checkpoints, LoRAs, text encoder)
├── st_files.py              write raw or malformed safetensors files (header bytes, sizes)
├── synthetic/               tiny synthetic Anima files with the real key layout
│   ├── dims.py              SyntheticDims: TINY_DIMS and REAL_DIMS
│   ├── layout.py            checkpoint_layout (28/40/52 blocks, 2 prefixes), lora_layout, modules
│   ├── values.py            deterministic values per dtype (seeded), scalar encoding
│   └── writers.py           write_checkpoint, write_lora (kohya, PEFT, with/without adaLN and TE)
├── unit/                    354 test files + 36 helper modules
│   └── arch_helpers.py, blockmap_helpers.py, blockmap_groups_helpers.py, cli_helpers.py,
│       inspect_helpers.py, lora_helpers.py, synthetic_helpers.py
└── integration/             22 test files, marker `integration`
    ├── inspect_real_helpers.py
    └── test_*.py            (see table below)
```

Note: `unit/` holds the helper modules (`*_helpers.py`, `fake_generate_script.py`, `fake_pillow.py`;
`png_helpers.py` since M3.8b) and `integration/` one (`inspect_real_helpers.py`); they are not collected as tests.

## Unit tests by area (file prefix)

| Prefix | Covers |
|--------|--------|
| `test_arch_*` (10 files) | detection, generations, errors, LoRA names, manifests, manifest files, profile, text encoder, variants |
| `test_io_*`, `test_st_files`, `test_real_files` | safetensors header reader, tensor data reader, progressive writer, scalar reader |
| `test_lora_format_*`, `test_lora_identify`, `test_lora_convert*`, `test_precision_*`, `test_conversion_*`, `test_scaled_fp8`, `test_short_names`, `test_import_rules`, `test_weights_*`, `test_safety_*`, `test_advice_*`, `test_methods_*`, `test_remap_*`, `test_merge_*`, `test_analyze_*`, `test_compare`, `test_recipe`, `test_core_hashing`, `test_lora_rank_limit` | LoRA errors, model, parser, recognizer, text encoder part, verdict on what a LoRA is |
| `test_compat_fix_math`, `test_compat_fix_numbers`, `test_compat_fix_sides`, `test_compat_fix_run`, `test_compat_fix_report`, `test_compat_fix_texts`, `test_compat_fix_request`, `test_compat_fix_errors`, `test_compat_fix_damaged`, `test_recipe_lora_fix`, `test_lora_output_precision` (helpers in `compat_fix_helpers.py`) | Conflict fix (M2.9a): projectors of both sides against a dense float64 SVD, amount 0 unchanged, amount 1 with all directions gives cosine 0 (and overlap under 1e-6 on the output side), reference never changed, byte determinism, realistic widths and ranks, different alphas, mixed dtypes; findings and their texts by case; request and recipe validation (huge integers included); rank limit from the headers, damaged results, read errors, torch failures mapped or let through |
| `test_cli_compat_fix`, `test_cli_compat_fix_usage`, `test_cli_compat_fix_format`, `test_cli_compat_fix_help`, `test_compat_fix_estimate`, `test_compat_fix_export`, `test_compat_fix_blocks_note`, `test_cli_recipe_lora_fix`, `test_compat_advice_fix`, `test_cli_compat_advice_fix`, `test_cli_compat_help_fix` | `compat-fix` command and the `fix_conflict` suggestion (M2.9b): usage errors with what to do (huge, non-ASCII and negative-zero values), a run that writes and reads back, `--check` writes nothing, one pass (the factors are read once, the check is never called), exact size estimate (mixed types, fp16 to fp32, every metadata mode), JSON (refused, failing after the LoRA, interrupted), exit codes, full schema 5 recipe text, blocks note; suggestion: always the second LoRA, not above cosine 0.5, not across generations, not in epochs, ready-to-use line read back by the real parser, unusual names and leading dashes |
| `test_inspect_*` (6 files) | file classification, paths, CSV rows, CSV destination, CSV write, groups |
| `test_blockmap_*` (7 files) | compute, CSV output, groups, labels, model, norms, run |
| `test_cli*` (5 files) | CLI parsing, encoding, inspect text, blockmap text and options |
| `test_atomic_file*`, `test_safe_write`, `test_jobs`, `test_messages`, `test_escape_surrogates`, `test_errors` | shared helpers |
| `test_synthetic_*`, `test_text_encoder_match` | the synthetic generator itself and text encoder matching |
| `test_package` | `__version__` and installed metadata |

Since M3 (not yet counted above): `test_bootstrap_*`, `test_runtime_*`, `test_cli_setup*`, `test_cli_models*`,
`test_preview_*`, `test_runtime_scripts_generate` and, from M3.5b, `test_cli_generate*` (a fake generation
script, `fake_generate_script.py`, speaks the line protocol: images, `PARTIAL:`/`KEPT:`, errors, signals;
helpers in `generate_helpers.py`), `test_preview_run_process*` (process group stop, second Ctrl+C, non-POSIX
path), `test_preview_gpu_memory`, `test_preview_output_name`. Unit total at M3.5b: 6871, coverage 100%. M3.6 adds
`test_cli_generate_merge*`, `test_preview_merge_*` (job file, source against `merge_checkpoints`, memory,
metadata, events), `test_runtime_scripts_generate_merge` (the hook with fake sd-scripts modules: served once,
split names, stamps), `test_weights_options`. Unit total at M3.6: 7081, coverage 100%.
M3.7a adds `test_cli_grid*` (usage, output, report, the fixes), `test_preview_grid_*` (axes, cells,
estimate, folder, job, memory, protocol, script) and `test_runtime_scripts_generate_grid` (the script with
fake torch and sd-scripts parts), with the helper `grid_helpers.py` (a fake child that speaks the
CELL/PARTIAL/IMAGE protocol from the job file). Unit total at M3.7a: 7319, coverage 100%. M3.7b adds `test_cli_grid_{help,queue,sheet}`,
`test_preview_grid_{queue,sheet*,lock}` , `test_runtime_scripts_sheet_draw` and `test_runtime_scripts_make_sheet`, with `fake_pillow.py` (the dev
venv has no Pillow). Unit total at M3.7b: 7540, coverage 100%. M3.8a adds `test_cli_blocks*` (parser, usage, plan, format, help), `test_preview_block_ranges`,
`test_preview_blocks_cells`, `test_preview_block_scale_request` and `test_preview_lora_block_scale`; it extends
`test_cli_grid*`, `test_preview_grid_*`, `test_preview_image_metadata`, `test_runtime_scripts_generate` and
`test_cli_generate_loras`. Unit total at M3.8a: 7668.
M3.8b adds `test_preview_blocks_scores` (pixel arithmetic, share floor, CSV, captions),
`test_preview_blocks_files` (ours or not, `.partial` deletion, publish by hard link, modes),
`test_preview_blocks_job` (cells as untrusted data), `test_runtime_scripts_blocks_draw` (fake Pillow:
read limits, scores, `DIFF`/`CSV`/`SCORE`, captions), `test_cli_blocks_format` (ranking, no-effect and
missing-score texts) and the helper `png_helpers.py` (small PNG byte strings with real chunks). It extends
`test_cli_blocks`, `test_cli_grid_report`, `test_preview_grid_protocol`, `test_preview_grid_sheet_layout`,
`test_preview_grid_sheet`, `test_runtime_scripts_sheet_draw`, `test_runtime_scripts_make_sheet` and
`test_preview_blocks_cells`. Unit total at M3.8b: 7820, coverage 100%.
M3.8c adds `test_cli_grid_scale` (plan, cells, labels, metadata, resume, `--check`, queue line,
problems), `test_cli_grid_scale_usage` (parser, `--scale-blocks`/`--scale-lora` rules, numeric axes, limits,
model axis refused, merge axes) and `test_preview_grid_scale` (selection, `scale_axis`, cells, labels, sheet).
It extends `test_cli_grid_help`. Unit total at M3.8c: 7895.
M3.9 adds `test_cli_explore` (run with a fake child, from the command line to the folder of cells),
`test_cli_explore_usage` (parser and usage rules, fixed weights refused, seeds, bounds), `test_cli_explore_format`,
`test_cli_explore_help`, `test_cli_explore_commands` (each line that `explore` prints is read back by the real
`merge` parser and built the way `merge` builds its request: it is the merge that was previewed),
`test_preview_explore_cells` (seeds, one-axis cells, `random_seed` per cell), `test_preview_explore_files`
(only our `explore.txt` is replaced) and `test_explore_support` (`grid_description` with `explore`,
`resume_text`, the generate options with `with_model` and `with_weights`, `ordered_bounds`). It extends
`test_cli_models` (the epilog lists `explore`). Unit total at M3.9: 7981.
`tmp_path_retention_policy = "failed"`
keeps only the temporary folders of failed tests.

## Integration tests

Marker `integration` (set with `pytestmark` in each file). Eight files read real files through the
`real_models_dirs` fixture and skip when the variable is unset. `test_blockmap_labels_real.py` reads
real LoRA files from the folders of a developer-local labels file and skips when that file is
absent. `test_cli_script.py` needs no model files.

| File | Reads real files | Notes |
|------|------------------|-------|
| `test_arch_real.py` | yes | profiles recognize the real checkpoints |
| `test_io_header_real.py` | yes | header reader on real files |
| `test_io_tensor_data_real.py` | yes | tensor reader |
| `test_lora_format_real.py` | yes | LoRA parser |
| `test_manifests_real.py` | yes | manifest data against real files |
| `test_synthetic_matches_real.py` | yes | synthetic layouts match real key layout and shapes |
| `test_inspect_real.py` | yes | `inspect` on real folders |
| `test_blockmap_real.py` | yes | block map on real LoRAs |
| `test_blockmap_labels_real.py` | yes, from the labels file | reads `~/.cache/anima-merger-dev/lora-labels.csv` (not `ANIMA_MERGER_TEST_MODELS`); skipped if absent |
| `test_blocks_draw_pillow.py` | no | real Pillow through `blocks_draw` and `sheet_draw` on small synthetic PNG cells (RGB, RGBA); skipped without Pillow (`importorskip`); marker `integration` |
| `test_cli_script.py` | no | runs the installed `anima-merger` script (next to `sys.executable`) as a subprocess with an argument list, on synthetic files (inspect, missing path, no arguments) |

`inspect_real_helpers.py` is imported by `test_inspect_real.py` and `test_blockmap_real.py`.

## Fixtures and the models variable

- `real_models_dirs` (conftest): reads `ANIMA_MERGER_TEST_MODELS`, splits on `os.pathsep`, expands
  `~`, resolves. Unset or empty: the test is skipped. A named folder that does not exist: the test
  fails (not skipped), so a typo is visible.
- `scratch_data_dir` (conftest, autouse, M4.9a): sets `ANIMA_MERGER_DATA_DIR` to a scratch folder of the
  session, so the History entries written by the operation commands never reach the user's own data
  folder. A test that sets or removes the variable itself still decides.
- `restore_language` (conftest, autouse): every test starts and ends in English.
- Running the real-file tests:

```bash
ANIMA_MERGER_TEST_MODELS=~/Modelli/Anima:~/LoRA/Anima .venv/bin/pytest -m integration
```

  Without the variable, `pytest -m integration` still collects 70 tests; the real-file ones skip.

- Real model files are never copied into the repository; `.gitignore` excludes `*.safetensors`,
  `*.ckpt`, `*.pt`, `*.bin` and `*.partial`.

## Synthetic models

`tests/synthetic/` writes small files with the real key names, prefixes and block counts, so the
unit tests can run without real models:

- checkpoints for 28 blocks (prefixes `net.` and `model.diffusion_model.`), 40 and 52 blocks
  (`net.`), via `checkpoint_layout` and `write_checkpoint`;
- LoRA files in kohya and PEFT formats, with and without adaLN modules, with a text encoder part,
  via `lora_layout` and `write_lora`;
- `TINY_DIMS` for speed, `REAL_DIMS` for the real shapes; values are deterministic from a seed.

Synthetic files are written into pytest's `tmp_path` (checked for `test_synthetic_writers.py`), not into the repository.

## Markers and options

- `integration`: registered in `pyproject.toml`. `--strict-markers` makes an unknown marker an
  error.
- No `e2e` marker exists yet (CLAUDE.md plans it for pytest-qt tests under `tests/e2e/`).
- Coverage: `pytest --cov` with `source = anima_merger`, branch coverage, `fail_under = 80`.
- Command used for the checks: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest --cov`.

## Surprises and deviations from CLAUDE.md

- CLAUDE.md lists `tests/fixtures/` and `tests/e2e/` in the planned layout. Neither exists.
- CLAUDE.md asks for "unit tests on tiny synthetic models" in `tests/unit/`; that is how the
  synthetic generator is used, and the generator itself lives in `tests/synthetic/`, outside
  both `unit/` and `integration/`.
- CLAUDE.md asks for "80% minimum coverage (ui/ and main.py excluded)". The coverage config has
  no `omit`, which is correct today because neither exists.
- `test_blockmap_labels_real.py` takes its real files from a developer-local cache path, not from
  `ANIMA_MERGER_TEST_MODELS`, so it does not follow the rule in CLAUDE.md for integration tests.
- Marker `integration` is documented as "read real model files or touch the filesystem". The
  `test_cli_script.py` tests touch the filesystem only and are not skipped without the models
  variable.

## Related areas

- [core.md](core.md): the modules these tests cover.
- [cli.md](cli.md): the commands exercised by `test_cli*` and `test_cli_script.py`.
- [INDEX.md](INDEX.md): overview and how to run the checks.
