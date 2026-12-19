Last updated: 2026-12-12

# Tests codemap - `tests/`

**Entry points:** `tests/conftest.py` (fixtures for unit and integration tests), `tests/e2e/conftest.py`
(fixtures of the real window), `pyproject.toml` (`[tool.pytest.ini_options]`: `testpaths = ["tests"]`,
`addopts = "-ra --strict-markers"`, markers `e2e` and `integration`).

## Counts

From `QT_QPA_PLATFORM=offscreen .venv/bin/pytest --collect-only -q -p no:cacheprovider`:

- 12,499 tests collected: 11,577 in `tests/unit/`, 852 in `tests/e2e/`, 70 in `tests/integration/`.
- 600 `test_*.py` files (527 unit, 51 e2e, 22 integration), 121,038 lines; with the helper modules,
  670 `.py` files and 126,708 lines.
- 43 helper modules in `tests/unit/` (not collected).
- Collection skips `tests/integration/test_blocks_draw_pillow.py` ("could not import PIL.Image"): the dev
  venv has no Pillow, so that module needs the runtime venv.

## Layout

```
tests/
├── conftest.py            fixtures: real_models_dirs, scratch_data_dir, restore_language
├── real_files.py          classify real files from their headers (checkpoints, LoRAs, text encoder)
├── st_files.py            write raw or malformed safetensors files (header bytes, sizes)
├── synthetic/             tiny synthetic Anima files with the real key layout
│   ├── dims.py            SyntheticDims: TINY_DIMS and REAL_DIMS
│   ├── layout.py          checkpoint_layout (28/40/52 blocks, 2 prefixes), lora_layout, modules
│   ├── values.py          deterministic values per dtype (seeded), scalar encoding
│   └── writers.py         write_checkpoint, write_lora (kohya, PEFT, with/without adaLN and TE)
├── unit/                  527 test files, 43 helper modules (*_helpers.py, fake_generate_script.py,
│                          fake_pillow.py, png_helpers.py, synthetic_helpers.py, ...)
├── integration/           22 test files, marker `integration`; inspect_real_helpers.py
└── e2e/                   51 test files, marker `e2e` (added automatically), real MainWindow
    ├── conftest.py        window fixtures, offscreen Qt, isolated environment
    ├── fakes.py           fake children that speak the `--events` protocol
    ├── helpers.py         wait_until, label_texts
    └── *_helpers.py       one per page or area (merge, bake, lora_merge, ..., runtime)
```

## Unit tests by area (file prefix)

| Prefix | Covers |
|--------|--------|
| `test_arch_*`, `test_io_*`, `test_st_files`, `test_real_files`, `test_lora_format_*` | architecture profiles, safetensors readers and writers, LoRA format |
| `test_merge_*`, `test_remap_*`, `test_methods_*`, `test_weights_*`, `test_precision_*`, `test_conversion_*`, `test_safety_*`, `test_analyze_*`, `test_recipe*` | checkpoint merge, remap between generations, methods, block weights, precision, safety checks, analysis |
| `test_lora_*` (apply, merge, extract, resize, delta, analysis) | LoRA operations and their numeric properties (weight 0 gives A, weight 1 gives B, extract then apply at full rank gives the source back) |
| `test_compat_*`, `test_compat_fix_*`, `test_cli_compat*`, `test_compat_advice_fix` | compatibility of LoRAs, `compat --epochs`, `compat-fix` (projectors, amount 0 and 1, byte determinism) |
| `test_cli_*` (incl. `test_cli_setup*`, `test_cli_models*`, `test_cli_generate*`, `test_cli_grid*`, `test_cli_blocks*`, `test_cli_explore*`, `test_cli_history*`, `test_cli_library*`) | command line parsing, usage errors, text and JSON output, exit codes, `--events` |
| `test_blockmap_*`, `test_inspect_*`, `test_compare`, `test_heatmap_*` | block map, file classification, comparisons, heat maps (data and terminal text) |
| `test_runtime_*`, `test_bootstrap_*` | data folder, settings, model catalog and links, install planner, runner, lock, hardware, launch, old data, uninstall |
| `test_preview_*`, `test_runtime_scripts_*` | generation requests and commands, memory profiles, grids, blocks, explore, sheets; the runtime scripts with fake torch, sd-scripts and Pillow |
| `test_viewmodel_*` | the Qt-free form logic of every page: forms, validation, arguments, recipes, result words (91 files) |
| `test_jobs_*` | job runner, queue, events, coalescing, display words |
| `test_library_*`, `test_history_*` | LoRA Library index, scan, search, pictures, Civitai parsing; History journal, entries, search, added files |
| `test_guide_*`, `test_i18n*` | explanation cards (schema, loader, labels, coverage of every option, drift from the code), interface catalogues |
| `test_atomic_file*`, `test_safe_write`, `test_messages`, `test_escape_surrogates`, `test_errors`, `test_package` | shared helpers, version and installed metadata |

## Integration tests

Marker `integration` (set with `pytestmark` in each file). Most files read real files through the
`real_models_dirs` fixture and skip when `ANIMA_MERGER_TEST_MODELS` is unset.

| File | Reads real files | Notes |
|------|------------------|-------|
| `test_arch_real.py`, `test_io_header_real.py`, `test_io_tensor_data_real.py`, `test_lora_format_real.py`, `test_manifests_real.py`, `test_synthetic_matches_real.py` | yes | profiles, readers and the synthetic layouts against real files |
| `test_inspect_real.py`, `test_blockmap_real.py`, `test_compat_real.py`, `test_lora_analysis_real.py`, `test_lora_extract_real.py`, `test_lora_merge_real.py`, `test_lora_resize_real.py` | yes | the operations on real files |
| `test_cli_*_real.py` (analyze LoRA, compat, extract, LoRA merge, LoRA resize) | yes | the commands on real files |
| `test_bootstrap_real_venv.py` | no | a real venv, installed step by step |
| `test_blockmap_labels_real.py` | yes, from the labels file | reads `~/.cache/anima-merger-dev/lora-labels.csv`, skipped if absent |
| `test_blocks_draw_pillow.py` | no | real Pillow through `blocks_draw` and `sheet_draw` on small PNG cells; skipped without Pillow |
| `test_cli_script.py` | no | runs the installed `anima-merger` script as a subprocess, on synthetic files |

## End-to-end tests (`tests/e2e/`)

- Drive the real `MainWindow` with pytest-qt (`qtbot`), `QT_QPA_PLATFORM=offscreen` set at the top of
  `tests/e2e/conftest.py`, so no display is needed.
- 852 tests in 51 files: every page in both languages and both modes (`test_every_page.py`), hand-overs
  (`test_journeys.py`, `test_preview_handoff.py`), the jobs (`test_queue_page.py`, `test_shutdown.py`),
  the Library, History and Runtime windows, Settings, and each operation page (check, start, recipe,
  help, problems). `test_manual_drift.py` fails when the generated part of the user manual
  (`DOCS/manual/`) no longer matches the option cards of the pages.
- The `e2e` marker is added to every test under `tests/e2e/` by `pytest_collection_modifyitems`
  (`tests/e2e/conftest.py`), so `pytest -m e2e` selects them.
- Jobs run with fake children: `fakes.py` (`run_script`, `ev`) writes small Python programs that speak the
  `--events` protocol; they go through the real `run_command`, so the process handling is the real one.
  Page helpers (`merge_helpers.py`, `library_helpers.py`, `preview_helpers.py`, `runtime_helpers.py`, ...)
  build tiny checkpoints and LoRAs and fill the page.

Fixtures in `tests/e2e/conftest.py`:

| Fixture | Scope | What it gives |
|---------|-------|---------------|
| `isolated_environment` | autouse | temporary data and config folders (never the user's own) |
| `collect_garbage_in_the_main_thread` | autouse | `gc` runs only on the main thread, as in the window (`ui/gc_guard.py`) |
| `keep_sigint_handler` | autouse | restores the SIGINT handler after each test |
| `settings_path`, `store` | function | the settings file and a `QSettings` in a temporary folder |
| `make_window` | function | builds `MainWindow` (type `MakeWindow`): optional `run` (fake child), `specs`, `locale_name`, confirmation callbacks; stops its jobs when the test ends |
| `window` | function | a shown window with the fake `FakeMerge` child |
| `page` | function | the Merge page of `window` (`page_of`) |
| `fake` | function | `FakeMerge`, the fake child of the Merge page, records the jobs |
| `models`, `out` | function | three tiny model files, and an output path, in `tmp_path` |

## Fixtures and the models variable (`tests/conftest.py`)

- `real_models_dirs`: reads `ANIMA_MERGER_TEST_MODELS`, splits on `os.pathsep`, expands `~`, resolves.
  Unset or empty: the test is skipped. A named folder that does not exist: the test fails, so a typo is visible.
- `scratch_data_dir` (autouse): sets `ANIMA_MERGER_DATA_DIR` to a session scratch folder, so History
  entries written by the commands never reach the user's data folder.
- `restore_language` (autouse): every test starts and ends in English.
- Running the real-file tests:

```bash
ANIMA_MERGER_TEST_MODELS=~/Modelli/Anima:~/LoRA/Anima .venv/bin/pytest -m integration
```

  Without the variable, `pytest -m integration` still collects 70 tests; the real-file ones skip.

- Real model files are never copied into the repository; `.gitignore` excludes `*.safetensors`,
  `*.ckpt`, `*.pt`, `*.bin` and `*.partial`.

## Synthetic models

`tests/synthetic/` writes small files with the real key names, prefixes and block counts, so the unit
tests run without real models: checkpoints for 28 blocks (prefixes `net.` and `model.diffusion_model.`),
40 and 52 blocks (`net.`), via `checkpoint_layout` and `write_checkpoint`; LoRA files in kohya and PEFT
formats, with and without adaLN modules, with a text encoder part, via `lora_layout` and `write_lora`;
`TINY_DIMS` for speed, `REAL_DIMS` for the real shapes. Values are deterministic from a seed. Files are
written into `tmp_path`, never into the repository.

## Markers, coverage and commands

- Markers (`pyproject.toml`): `e2e` (drives the real window), `integration` (reads real files or touches
  the filesystem). `--strict-markers` makes an unknown marker an error.
- Coverage (`[tool.coverage.*]`): `source = anima_merger`, branch coverage, `fail_under = 80`. Omitted:
  `*/runtime_scripts/*` (run only in the runtime venv), `*/anima_merger/ui/*` and `*/anima_merger/main.py`
  (measured by the e2e tests instead).
- Checks: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest --cov` (unit, integration and e2e together).
- Run only the window tests: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -m e2e`.

## Surprises and deviations from the project rules

- The planned layout lists `tests/fixtures/`. It does not exist; the synthetic generator lives in `tests/synthetic/`.
- The project rules ask for unit tests on tiny synthetic models in `tests/unit/`. The generator itself is outside
  both `unit/` and `integration/`.
- `test_blockmap_labels_real.py` takes its real files from a developer-local cache path, not from
  `ANIMA_MERGER_TEST_MODELS`.
- Marker `integration` is documented as "read real model files or touch the filesystem"; `test_cli_script.py`
  touches the filesystem only and is not skipped without the models variable.
- The `ui/` package and `main.py` are excluded from coverage, as the project rules ask; their behaviour is checked
  by `tests/e2e/`, which is not measured either.

## Related areas

- [core.md](core.md): the modules the unit tests cover.
- [cli.md](cli.md): the commands exercised by `test_cli*` and the `--events` tests.
- [app.md](app.md) and [gui.md](gui.md): the packages and the window that the other tests cover.
- [INDEX.md](INDEX.md): overview and how to run the checks.
