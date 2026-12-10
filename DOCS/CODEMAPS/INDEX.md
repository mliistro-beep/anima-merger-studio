Last updated: 2026-11-17

# Codemap index - Anima Merger Studio

Package `anima-merger` 0.1.0.dev0, Python 3.12+ (developed on 3.14). Source of truth: the code
under `src/anima_merger/`.

## What the app is today

A command line tool with twenty-two commands: `inspect`, `blockmap`, `merge`, `bake`, `lora-merge`, `compat`, `compat-fix`, `lora-resize`, `extract`, `convert`, `remap`, `recipe`, `analyze`, `compare`, `setup`, `models`, `library`, `history`, `generate`, `grid`, `blocks`, `explore`. Since M4.2b there is also a GUI
(`anima-merger gui`, or `anima-merger` alone when a display is available), built page by page in M4: see
"Planned layout not present yet" below. The core operations are pure Python callables under `core/`, which the CLI calls
the same way a future GUI would.

Operations available today:

- `inspect PATH...`: say what each model file is (Anima checkpoint, LoRA, text encoder, not Anima,
  rejected, unreadable), from the safetensors header only; optional CSV export.
- `blockmap PATH...`: for each LoRA of the 28-block generation, the size of its weight update per
  block and component; optional labels file, output tables, SHA-256 hashes.
- `merge A B [MORE] --out FILE`: checkpoint merge with a method and per-block weights, `--check` to only check.
- `bake CHECKPOINT --lora FILE [--strength S] [--weights TEXT] [--source-blocks N] ... --out FILE`: LoRAs baked into a
  checkpoint, per-LoRA options after their `--lora`; `--te-dir DIR` saves the text encoder parts apart; `--check`.
- `lora-merge --lora FILE [--strength S] [--weights TEXT] [--source-blocks N] ... --out FILE`: LoRAs merged into one
  LoRA, `--mode concat|svd` (`--rank N` for svd, with `--rank-method`/`--rank-param` as a maximum), `--no-te`,
  `--metadata`, `--format`, `--precision`, `--check`.
- `lora-resize LORA --out FILE [--rank N] [--rank-method M --rank-param X]`: a LoRA to a smaller rank, fixed or per
  module by a rule; `--check` reads the factors and writes nothing, `--csv FILE` one row per module.
- `extract --base A --tuned B --out FILE [--rank N] [--rank-method fixed|sv_ratio|sv_fro --rank-param X]`: a LoRA
  from the difference of two checkpoints; `--include adaln,llm_adapter`; `--check` reads headers only; `--csv FILE`.
- `compat --lora A [--strength S] [--weights TEXT] --lora B [...] [--base CKPT]`: the compatibility of 2-8 LoRAs
  (cosine, overlap, strength, traffic light, block map of the worst pair, ready-to-use suggestions), `--json`, `--csv`.
- `compat-fix --keep A --fix B --out FILE [--side output|input] [--amount X] [--directions all|N] [--blocks LIST]`:
  the conflict fix between two LoRAs (B is written again as a new LoRA without what it has in common with A;
  before/after table, `--check`, `--json`); `compat` suggests it with a ready-to-use line.
- `compat --epochs FOLDER | FILE FILE [...] [--strength S] [--weights TEXT] [--base CKPT]`: the epochs of one LoRA
  compared with each other (2-30 files: growth, movement, cosines, blocks, signs of overcooking, candidate epochs),
  `--json`, `--csv`.
- `convert FILE --out FILE`: precision, LoRA format or checkpoint prefix.
- `remap LORA --out FILE --blocks N`: a LoRA to a larger generation.
- `recipe FILE`: show the recipe stored in a merged file.
- `analyze FILE`: facts and integrity of a checkpoint, or the analysis of a LoRA (modules, terminal heatmap, effective rank, training settings, tags, trigger candidates), with `--json` and `--csv`. `compare A B`: distances per block and component.

Since M3.1 there is also `src/anima_merger/runtime/` (no Qt, no command yet): `data_dir.py` (default data
and config folders per operating system, `ANIMA_MERGER_DATA_DIR`, `check_data_dir`, `DataDirError`),
`paths.py` (`RuntimePaths`: `venv/`, `sd-scripts/`, `models/`, `markers/`, `generated/`, `work/`, `logs/`;
`create_folders`; `pictures` and `default_images_dir` since M4.7f) and `settings.py` (`Settings` and `LinkedModel`, strict frozen pydantic models;
`load_settings`, `save_settings`; `SettingsError`, `InvalidSettings`, `UnsupportedSettingsVersion`).
`data_dir.py` and `paths.py` import only the standard library and stdlib-only core modules, because the
launcher will run them before the venv exists. Tests: `tests/unit/test_runtime_*.py`.

Since M3.2 there is `src/anima_merger/bootstrap/plan.py` (standard library only): `plan_install(paths,
request)` returns the install steps still missing (`InstallStep`: key, title, command as an argument tuple,
working folder, marker, stamp) and the problems that prevent running them (`InstallPlan`); `install_pending`,
`gpu_check_pending`; constants `SD_SCRIPTS_COMMIT`, `EXTRA_PACKAGES`, `GPU_CHECK`, `PYTHON_CANDIDATES`.
Nothing runs the steps yet (M3.3). Tests: `tests/unit/test_bootstrap_plan.py`.

Since M3.3a the steps can be run: `bootstrap/runner.py` (`run_plan`, `clean_environment`, `clean_line`,
events `StepStarted` and `OutputLine`, errors `InstallError`, `PlanNotReady`, `StepFailed`),
`bootstrap/tools.py` (`find_python`, `find_git`), `bootstrap/lock.py` (`install_lock`,
`SetupAlreadyRunning`), `runtime/data_dir_access.py` (`prepare_data_dir`: owner and write access of the
data folder) and the command `setup [--check] [--reinstall-app] [--data-dir DIR]` (`cli_setup.py`,
`cli_setup_format.py`; torch is never loaded). Tests: `tests/unit/test_bootstrap_*.py`,
`test_cli_setup.py`, `test_runtime_data_dir_access.py`, `tests/integration/test_bootstrap_real_venv.py`.

Since M3.3b: `launcher.py` at the repository root (system Python, standard library only) and
`bootstrap/launch.py` (`launch`: find the data folder, install what is missing, start the app from the venv);
`bootstrap/session.py` (`prepare`, `install`, shared by `setup` and the launcher); `bootstrap/hardware.py`
(`detect_hardware`, problems, warnings and lines); `runtime/data_dir.py` gained `saved_data_dir` (the data
folder read from the settings file without pydantic) and `runtime/data_dir_access.py` gained
`check_data_dir_access` (read-only check run at every start). Tests: `tests/unit/test_bootstrap_hardware.py`,
`test_bootstrap_launch.py`.

Since M3.4a the model files the previews need can be linked: `runtime/model_catalog.py` (`CATALOG`: text
encoder and VAE with size and SHA-256; `catalog_model`), `runtime/model_check.py` (`verify_model_file`:
size first, then SHA-256; `file_facts`; the pure `model_state`), `runtime/model_search.py` (`search_roots`,
`find_candidates`: by name and size in a few known folders, proposals only; `real_path`: links
followed, the path itself when that fails), `runtime/settings.py` gained
`with_linked_model` and `without_linked_model`, and the command `models [link NAME FILE | unlink NAME |
verify]` (`cli_models.py`, `cli_models_format.py`, `cli_models_help.py`; torch is never loaded, model files are only read).
Tests: `tests/unit/test_runtime_model_*.py`, `test_cli_models.py`.

Since M3.4b a missing model can be downloaded, only when the user asks: `runtime/model_download.py`
(`download_model`: urllib only, fixed Hugging Face addresses from `source_url`, `is_hugging_face_url` for
the first address and every redirect, `<name>.partial` with a lock and resume by `Range`, size and SHA-256
checked before the file gets its name through a hard link, an existing file never replaced) and the action
`models download NAME`. Tests: `tests/unit/test_runtime_model_download.py` (a local HTTP server, never the
network).

Since M3.5a the parts of image generation that need no GPU exist, ported from Anima LoRA Studio:
`preview/vram_profile.py` (`PROFILES`, `estimate_mib` and `ram_mib` scaled by the block count,
`fallback_chain`), `preview/profile_choice.py` (`usable_profiles` from free GPU memory and RAM),
`preview/samplers.py` (Euler and ER-SDE; with `runtime_scripts/generate.py` the only torch importers
outside `core/`), `preview/lora_keys.py` (PEFT to kohya names), `preview/request.py`
(`GenerationRequest`, `LoraUse`, `generation_request`), `preview/image_metadata.py` (PNG texts, file
names only), `preview/command.py` (`generation_launch`: the argument list for the Python of the runtime
venv), `preview/script_run.py` (the script's options, `try_profiles`, `report_loras`, `give_name`) and
`runtime_scripts/generate.py` (the calls into torch, sd-scripts and Pillow; not in the coverage measure,
it takes the block count from the app). Tests: `tests/unit/test_preview_*.py`,
`test_runtime_scripts_generate.py`.

Since M3.5b the command `generate --model CKPT --prompt TEXT [--negative TEXT] [--out FILE] [--lora FILE
[--strength S]]... [--width/--height/--steps/--cfg/--seed/--sampler/--flow-shift] [--no-hash] [--check]` makes
one image (`cli_generate.py`, `cli_generate_parser.py`, `_help`, `_plan`, `_loras`, `_models`, `_output`,
`_context`, `_format`, `_hashes`, `_report`, `_errors`). New in `preview/`: `run_process.py` (`run_child`,
`spawn_process`: the script runs in its own process group; SIGINT, SIGTERM and SIGHUP stop the whole group,
SIGTERM then SIGKILL after `KILL_GRACE_S`; lines read with `bootstrap/runner.py::LineSplitter`),
`gpu_memory.py` (free memory from `nvidia-smi`), `memory_plan.py` (the profile chosen for the free memory)
and `output_name.py` (`MODEL_sSEED_DATE-TIME.png`, `-2`, `-3` when taken). Protocol lines of the script:
`INFO:`, `PROFILE:`, `STEP:`, `WARN:`, `ERROR:`, `IMAGE:`, `PARTIAL: created` (the `.partial` was created
with `O_EXCL|O_NOFOLLOW`) and `KEPT:` (finished image kept as `.partial` because the name was taken; never
removed). Tests: `tests/unit/test_cli_generate*.py` (with `fake_generate_script.py` and
`generate_helpers.py`), `test_preview_run_process*.py`, `test_preview_gpu_memory.py`,
`test_preview_output_name.py`.

Since M3.6 `generate --merge A B [C ...]` (instead of `--model`, with the `merge` options shared through
`cli_merge_options.py` and `core/weights_options.py::build_weights`) merges the checkpoints in memory while
the DiT loads. App side: `cli_generate_merge.py` (`check_merge`, RAM advice with the ready `merge` line),
`cli_generate_merge_text.py` (summary, ready line with `--precision bf16`), `preview/merge_job.py` (the JSON
job in `work/`, O_EXCL|O_NOFOLLOW 0600, source stamps, stale-file sweep), `preview/request.py::MergeUse`,
`SPLIT_NAME` (split-model names refused). Script side: `runtime_scripts/generate.py::_merged_weights`
replaces `library.lora_utils.MemoryEfficientSafeOpen` (and `get_split_weight_filenames`) while the DiT loads
and fails unless the merged file was served exactly once; `preview/merge_source.py::MergedTensorFile` serves
`core.merge_tensors.merged_tensors` one tensor at a time in bf16; `preview/merge_build.py` rebuilds the
`MergeRequest`. Protocol line `MERGE: n/total`; `MERGE_RAM_MIB` in `preview/vram_profile.py`. Tests:
`test_cli_generate_merge*.py`, `test_preview_merge_*.py`, `test_runtime_scripts_generate_merge.py`,
`test_weights_options.py`.

Since M3.7a `grid` (the `generate` base options plus axes `--x/--y/--z NAME=v1,v2,...` and `--out DIR`)
makes up to 100 cells in one runtime process. App side: `cli_grid.py` (run, resume, exit codes),
`cli_grid_parser.py`, `cli_grid_help.py`, `cli_grid_plan.py` (one request per cell through
`generation_request`, model-axis and merge checks, heaviest cell for the memory plan),
`cli_grid_format.py`, `cli_grid_report.py`; `preview/grid_axes.py` (names, parsing, duplicates by value),
`grid_cells.py` (expansion, x fastest, `cell_XX-YY[-ZZ]` names, `group_cells` by load key),
`grid_estimate.py` (`LOAD_SECONDS` 10, `MERGE_LOAD_SECONDS` 40, `STEP_SECONDS` 2 at 1 MP, latent RAM),
`grid_folder.py` (`grid.json` with the definition and the model files' path, size and mtime; published by
hard link, read through `merge_job.read_job_bytes` with a 1 MiB limit), `grid_job.py` (private job file
`grid-*.json` in `work/`, `MAX_GRID_JOB_BYTES` checked before hashing), `grid_command.py`,
`grid_script.py`. Script side: `runtime_scripts/generate_grid.py` (texts encoded once, one DiT load per
group, latents on the CPU, VAE once, OOM moves to the next profile and redoes only unwritten cells),
built on the public helpers of `runtime_scripts/generate.py`. Protocol line `CELL: n/total`. Tests:
`test_cli_grid*.py`, `test_preview_grid_*.py`, `test_runtime_scripts_generate_grid.py`, helper
`grid_helpers.py`.

Since M3.7b the end of a grid builds its summary sheet(s): `preview/grid_sheet.py`, `grid_sheet_layout.py`
(pure layout: positions, labels, shortening, one sheet per z value), `grid_sheet_job.py` (the sheet part of
the job, validated names), `grid_sheet_files.py` (our sheets carry a JPEG COM mark; only those are replaced;
`.partial` handling) on the app side; `runtime_scripts/sheet_draw.py` (Pillow, lazily imported, PNG only,
pixel cap) and `runtime_scripts/make_sheet.py` (sheet-only run, no torch) on the script side. A complete
folder rebuilds only the sheet. `grid --queue FILE...` (`cli_grid_queue.py`, `preview/grid_queue.py`: one
grid per line, shlex with comments only at a line start or after whitespace, `--out` required, 50 grids,
1 MiB per file read through `read_job_bytes`) plans every line first, then runs the grids in order with a
summary. `preview/grid_lock.py`: `grid.lock` (O_EXCL, PID and host) keeps one run per grid folder, with
stale locks replaced. Protocol line `SHEET:`. Pillow is pinned in `bootstrap/plan.py::EXTRA_PACKAGES` and
checked by the venv verify step. Tests: `test_cli_grid_{help,queue,sheet}.py`,
`test_preview_grid_{queue,sheet*,lock}.py`, `test_runtime_scripts_{sheet_draw,make_sheet}.py`, with `fake_pillow.py`.

Since M3.8a the cells part of the Effective Block Analyzer: `blocks --model CKPT --prompt TEXT
--lora FILE [--value V] [--groups N | --blocks LIST] [--out DIR] [the generate options]`. It is a grid with one
row: a reference (the LoRA as it is), one cell per group of blocks scaled to `--value` (default 0), and the LoRA
off. App side: `cli_blocks.py` (`run_blocks`), `cli_blocks_parser.py`, `cli_blocks_plan.py`, `cli_blocks_format.py`,
`cli_blocks_help.py`; `cli_grid.py::run_planned` is shared with `grid`. `preview/block_ranges.py` (block lists,
groups, labels), `preview/blocks_cells.py` (the cells as a grid axis `cell`), `preview/lora_block_scale.py` (which
block a key belongs to, from `core/arch`; scaled `lora_up` tensors). Script side: `runtime_scripts/generate.py`
scales the blocks while the LoRA is read (`_lora_blocks_scaled`, after the PEFT renaming). `preview/request.py`
gained `BlockScale` and `LoraUse.block_scale`. Unit total at M3.8a: 7668.

Since M3.8b `blocks` scores its cells against the reference and writes the results.
`preview/blocks_scores.py` (no Pillow): `mean_diff` (mean absolute channel difference, 0-255),
`changed_pct` (pixels above `CHANGED_THRESHOLD` 8), `share_of_effect` (cell over LoRA off; unknown
below `OFF_MIN_MEAN_DIFF` 0.05), ranking, CSV text, captions, grey difference cells (`DIFF_GAIN` 4).
`preview/blocks_files.py` (standard library): `diff_NN.png` and `blocks.csv` written as `.partial`,
published by hard link; a file is replaced only if it carries our mark (a `tEXt` `Software` chunk
for the PNG, the header line for the CSV); a stale `.partial` is deleted only if it is ours.
`runtime_scripts/blocks_draw.py` (Pillow; cells read as untrusted PNG within size caps) writes them
and says `DIFF:`, `CSV:`, `SCORE:`; `sheet_draw.py` scores first, then draws. An x-only sheet wraps
at `MAX_COLUMNS` 4 (`grid_sheet_layout.py`, bands), with a framed diff band (`FrameOp`, `DiffCell`)
under the cells; this applies to `grid` too. `run_process.py` parses the new lines; `cli_grid_report.py`
keeps at most `MAX_CELLS` scores; `cli_blocks_format.py` prints the ranking. A complete folder is
rebuilt without models by `make_sheet.py`, which also rewrites the diffs and table. Unit total at M3.8b: 7820.

Since M3.8c `grid` has a scale axis, `--x/--y/--z scale=V1,V2,...`, with `--scale-blocks LIST`
(one selection, at most 256 items, blocks below 256) and `--scale-lora N` (default 1). It reuses the
per-block LoRA scaling of M3.8a: the blocks really scaled are those of the selection the LoRA has weights
in; value 1 is no block scale. Works with `--merge` and the merge axes, refused with a model axis. Labels
`blocks 12-15 x0.5` (`LoRA 2 ...` with several LoRAs) in `grid.json` and the sheet; `scale_lora` in
`grid.json` only with a scale axis. Numeric axes now refuse non-ASCII, spaces and `_`. New:
`preview/scale_axis.py`, `cli_grid_scale.py`; changed: `grid_axes`, `grid_cells`, `block_ranges`,
`blocks_cells`, `grid_sheet`, `grid_folder`, `cli_grid_parser`, `cli_grid_plan`, `cli_grid_help`,
`cli_blocks_plan` (shares `again_problems`). Unit total at M3.8c: 7895.

Since M3.9 `explore --merge A B [C ...] --prompt TEXT [--count N] [--low X] [--high X] [--explore-seed S]
[--out DIR]` makes N temporary merges, each with random per-block weights drawn from its own seed (`MergeUse.random_seed`,
`core/weights_presets.py::random_weights`); the seeds come from `random.Random(explore seed)`, a fresh seed from `secrets`
when none is given. It is a `grid` with one axis (`cell`): folder `explore_merge_*`, `grid.json` with `definition.explore`,
resume, lock and sheet are shared. After the run it prints and writes `explore.txt` with one ready `anima-merger merge`
line per cell (`--precision bf16 --random-seed N --low X --high X --out <folder>/explore_wseed_N.safetensors`, absolute
paths). New: `preview/explore_seeds.py`, `explore_cells.py`, `explore_files.py`, `cli_explore*.py` (5 modules); changed:
`cli.py`, `cli_parsers.py`, `cli_generate_parser.py`, `cli_generate_merge_text.py`, `cli_grid*.py`, `preview/grid_folder.py`,
`core/weights_presets.py` (`ordered_bounds` is public). Unit total at M3.9: 7981.

Not present:
previews, library, history.

## Codemaps

| File | Covers |
|------|--------|
| [core.md](core.md) | `src/anima_merger/core/`: packages, public API, dependencies, error hierarchy, data files |
| [cli.md](cli.md) | `cli.py`, `cli_format.py`, `cli_blockmap.py`, `cli_blockmap_format.py`: commands, lazy imports, exit codes |
| [tests.md](tests.md) | `tests/`: layout, helpers, synthetic models, markers, `ANIMA_MERGER_TEST_MODELS` |

`src/anima_merger/guide/` (M4.1, no Qt): `card.py` (frozen pydantic `Card` and `CardValue`, key
rules, the card label is its weakest claim), `labels.py` (guide labels <-> core `Reliability`, display text
per language), `loader.py` (`load_guide(lang)`, `read_guide(root, lang)`, `Guide` with `card`, `option_card`,
`cards_of`, `label`), `errors.py` (`GuideError` and subclasses); texts as package data in
`guide/texts/{it,en}/<command>.toml`. Tests: `test_guide_{card,coverage,drift,labels,loader}.py`; the coverage
test reads `cli.build_parsers()` and keeps the commands still without cards in `PENDING_COMMANDS`.

## Dependency direction

```
cli.py ──> cli_format.py ──> core.arch, core.inspect
  └─ (lazy, blockmap only) cli_blockmap.py ──> cli_blockmap_format.py ──> cli_format.py, core.arch
                           └─> core.blockmap  (imports torch)

core.inspect ──> core.lora_format ──> core.arch ──> core.io, core.messages
core.blockmap ──> core.inspect (result, scan), core.lora_format, core.arch, core.io_tensor_data (torch)
core.io  ──> core.errors        core.jobs and core.escape: no internal dependencies
```

Rules visible in the code (checked by static import analysis and a runtime check):

- `core/` never imports Qt. No module under `src/` imports PySide6.
- `cli` imports neither torch, numpy nor pydantic. The `blockmap` command loads them on use.
- `core.inspect` is free of torch, numpy and pydantic.
- Only twenty-five modules import torch directly: `core/compat_measures.py`, `core/compat_run.py`, `core/compat_fix_math.py`, `core/compat_fix_correct.py`, `core/compat_fix_measure.py`, `core/compat_fix_load.py`, `core/compat_fix_guard.py`, `core/compat_fix_tensors.py`, `core/lora_analysis_weights.py`, `core/lora_extract_factors.py`, `core/lora_extract_tensors.py`, `core/lora_merge_factors.py`, `core/lora_merge_tensors.py`, `core/lora_apply_tensors.py`, `core/lora_apply_rounding.py`, `core/io_tensor_data.py`, `core/precision.py`, `core/methods.py`, `core/merge_tensors.py`,
  `core/analyze_compare.py`, `core/analyze_math.py`, `core/analyze_scan.py`, `core/lora_delta.py`,
  `core/blockmap/norms.py`, `core/blockmap/info_out.py`; `core/lora_format/convert.py` reaches it
  through `core/precision.py` and is not exported by `core/lora_format/__init__.py`. pydantic is used by `core/blockmap/labels.py`,
  `core/blockmap/info_out.py` and `core/arch/manifest_files.py` (the last one lazily).

## Entry points

- Console script `anima-merger` = `anima_merger.cli:main` (`pyproject.toml`).
- `python -m anima_merger` runs `__main__.py`, which calls the same `main`.
- Package version: `anima_merger.__version__` = `0.1.0.dev0`.

## Running the checks

Commands from `CLAUDE.md` and `DOCS/CONTRIBUTING.md`, run from the repository root:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/pytest --cov     # tests, coverage fail_under = 80
.venv/bin/ruff check src tests
.venv/bin/ruff format src tests
.venv/bin/mypy                                       # strict, files = src, tests
.venv/bin/bandit -c pyproject.toml -r src
.venv/bin/pip-audit
ANIMA_MERGER_TEST_MODELS=DIR1:DIR2 .venv/bin/pytest -m integration   # real files, optional
```

`tests/e2e/` drives the real window with pytest-qt (marker `e2e`, `QT_QPA_PLATFORM=offscreen` set in its `conftest.py`).

## Size (lines, `wc -l`)

- `src/anima_merger/**/*.py`: 52,677 lines in 386 files (all modules, from the working tree).
- `tests/**/*.py`: 79,091 lines; the 376 `test_*.py` files are 74,936 of them.
- Tests collected: 8,051 (`pytest --collect-only`), of which 70 carry the `integration` marker.

## Planned layout not present yet

Since M4.2a: the global option `--events` (`cli_events.py`: one JSON event per line, `line`, `progress`,
`exit`), `core/child_output.py` (output pump and process stopping shared by `bootstrap/runner.py` and
`jobs/runner.py`) and the Qt-free package `jobs/` (`events`, `spec`, `runner`, `queue`, `drive`). Tests:
`test_cli_events.py`, `test_jobs_*.py`.

Since M4.2b: `anima-merger gui` and `anima-merger` alone (with a display, `display.py`) open the window.
`main.py` (QApplication, Fusion) and the package `ui/` (`main_window`, `queue_page`, `settings_page`,
`job_worker`, `pages`, `placeholder_page`, `app_icon`, `widgets/`) are the only code that imports Qt and are not
measured by coverage. Qt-free helpers: `jobs/coalesce.py`, `jobs/display.py`, `runtime/language.py`,
`runtime/settings_edit.py`; the setting `explanation_language` is in `runtime/settings.py`.

Since M4.3: the Qt-free package `heatmap/` (model, builders, palette, terminal render, `view.py` geometry) and
`--heatmap` on `analyze`, `compare`, `compat` (`cli_heatmap*.py`); the Qt-free package `viewmodel/` (form logic of
the pages, 100% coverage); shared widgets in `ui/widgets/` (`help_card`, `model_picker`, `block_weights`,
`heatmap_view`, `mode_switch`, `path_picker`, `problem_list`, `command_view`, `styles`) and `ui/gc_guard.py`.

Since M4.4a/M4.4b: the Merge and Bake LoRA pages. Qt-free: `viewmodel/merge_*.py` and `viewmodel/bake_*.py` (form,
command arguments through `jobs.spec.job_args`, validation, recipe loading, hidden-options note, result text) and
`viewmodel/form_checks.py` (`FormProblem` and the checks both pages share: files, output, precision). Qt:
`ui/merge_page.py` + `merge_fields.py`, `ui/bake_page.py` + `bake_fields.py`, `ui/widgets/lora_list.py` (LoRA
rows, up to 25, weights dialog), and the parts every operation page reuses: `ui/job_tracker.py` (jobs of a page),
`ui/debounced_check.py` and `ui/form_gate.py` (validation off the GUI thread, problems, blocker),
`ui/recipe_session.py` (recipe load, background hash checks of the sources, notes), `ui/background_call.py`,
`ui/recipe_dialog.py`, `ui/page_texts.py`. Tests: `tests/unit/test_viewmodel_*.py`, `tests/e2e/test_*_page*.py`.

Since M4.4c: the Convert page (`convert --precision|--format|--prefix` and `remap`, no Check, no recipe).
Qt-free: `viewmodel/convert_{form,choices,validation,hidden,result}.py`; `viewmodel/model_summary.FileFacts` (kind,
blocks, prefix, tensor types, LoRA format, text encoder part, remap stamp read by `core/inspect/classify.py`). Qt:
`ui/convert_page.py` + `convert_fields.py`, `ui/widgets/choice_combo.py` (items switched off with the reason);
`ModelPicker.facts()`/`facts_changed`, `HelpButton.set_key`.

Since M4.4d: the bilingual window. `src/anima_merger/i18n/` (no Qt): `t`, `tn`, `N_`, `set_language`,
`current_language` in `__init__.py`; `model.py` (light, no pydantic: the launcher path imports it), `catalogue.py`
(TOML read and checked with pydantic, imported only for a language other than English), `plurals.py`, `errors.py`;
texts in `i18n/texts/<language>/<domain>.toml`, English is the source. `ui/language_setup.py` sets the language once
at the start and installs Qt's `qtbase_<language>.qm`. `core/messages.message_t` builds translated messages.
`tests/unit/test_i18n_catalogue.py` is the guard: missing or orphan texts, placeholders, and raw text in `ui/`,
`viewmodel/` and `jobs/`.

Since M4.5a: the Merge LoRA page (`lora-merge`). Qt-free: `viewmodel/lora_merge_{form,validation,generations,hidden,
recipe,result}.py`; shared with Bake: `viewmodel/lora_row_checks.py` (row checks, `lora_floor`) and
`viewmodel/hidden_note.py`. Qt: `ui/lora_merge_page.py` + `lora_merge_fields.py`; `ui/widgets/lora_list.py` takes a
`LoraListSettings`. Block weights of every row are written for the target generation, the largest among the LoRAs.

`ui/operation_page.py`: `OperationPage` and `OperationFields`, the base of the pages with Check, Start and a recipe
(Bake LoRA and Merge LoRA): buttons, results, form gate, job tracker, recipe session; each page keeps its fields, texts,
jobs and recipe through small hooks. `ui/merge_page.py` and `ui/convert_page.py` do not use it.

Since M4.5b: the Resize LoRA page (`lora-resize`), on `OperationPage`. Qt-free: `viewmodel/lora_resize_{form,validation,
hidden,recipe,result}.py`; shared with Merge LoRA: `viewmodel/rank_numbers.py` (rank and rank number), `viewmodel/
lora_choices.py` (mode, metadata, format, precision). Qt: `ui/lora_resize_page.py` + `lora_resize_fields.py`,
`ui/rank_rule_widgets.py`. `FileFacts.dit_modules` tells a LoRA with only a text encoder part from one with modules
outside the blocks. Check reads the factors and reports the energy; the CSV table is written only by Start.

Since M4.5c: the Extract LoRA page (`extract`), on `OperationPage`. Qt-free: `viewmodel/lora_extract_{form,validation,
hidden,recipe,result}.py`; the result reuses `table_asked` and `written_file` of `lora_resize_result` (same table rule)
and reads the energy kept from the `Energy kept:` line of the command. Qt: `ui/lora_extract_page.py` +
`lora_extract_fields.py` (two checkpoint pickers, the order note, the rank rule widgets with `sv_cumulative` and
`sv_knee` switched off). Check reads the headers only; the CSV table is sent only with Start.

Since M4.6a: the Analysis page (`analysis`), not on `OperationPage`: it runs no command. Qt-free:
`viewmodel/analysis_form.py` (two modes, checks, hidden note), `viewmodel/analysis_run.py` (calls `analyze_checkpoint`,
`analyze_lora` and `compare_checkpoints` in a thread, decides checkpoint or LoRA as `cli_analyze` does, keeps the report
text of the command, builds the heat map, saves JSON and CSV with the functions of the command),
`viewmodel/progress_box.py` (progress and stop shared with the worker thread). Qt: `ui/analysis_page.py` +
`analysis_fields.py`, with `widgets/heatmap_view.py`. The texts of `heatmap/view.py` and of the builders for checkpoint,
LoRA and comparison go through `t()` (the CLI never sets a language, so it stays English).
`viewmodel/analysis_failure.py` gives the sentence of a failed read, comparison, check or save, with the advice of the CLI.

Since M4.6b: the Compatibility page (`compatibility`), a reading page like Analysis. Qt-free:
`viewmodel/compat_form.py` (2 to 8 LoRA rows and the optional base: checks, notes, hidden note),
`viewmodel/compat_run.py` (reads the inputs as `compat` does through `cli_lora_entries`, calls
`check_compatibility` in a thread, keeps the report text, the two maps of every pair and the rows measured;
`merge_rows` applies a suggestion's strength or block weights to those rows), `viewmodel/lora_target_checks.py` (the
generation and weights checks shared with Merge LoRA). Qt: `ui/compat_page.py` + `compat_fields.py` (the `LoraList`
of Merge LoRA), `widgets/save_bar.py` (Save JSON / Save CSV, shared with the Analysis page). "Use in Merge LoRA" goes
through `PageContext.use_in_lora_merge` to `MainWindow.use_in_lora_merge`, which fills the Merge LoRA page with the
rows and keeps its other choices. `heatmap/build_compat.py` goes through `t()` as well.

Since M4.6c: the epochs mode of the Compatibility page (`CompatMode` in `viewmodel/compat_form.py`). Qt-free:
`viewmodel/epochs_form.py` (folder or files, options given once, `look_at_epochs` reads the headers as the command does,
checks, hidden note), `viewmodel/epochs_run.py` (calls `cli_compat_epochs.epochs_request` and `measure_epochs`, made
public for this, keeps the report text and the map, words the summary). `heatmap/build_epochs.py`: the share of the
energy per block, one row per epoch (new: the command has no map for the epochs). Qt: `ui/epochs_fields.py` (the look
runs in a `BackgroundCall`), `ui/epochs_result.py` (candidates, signs, map).

Since M4.6d: the Fix conflict page (`compat-fix`), a job page like Resize LoRA (`compat-fix --events`; Check is
`--check`, which reads the factors; `--json` is sent only with Start). Qt-free: `viewmodel/compat_fix_form.py`
(the form, its numbers read with the rules of `cli_compat_fix_parser`, the job), `compat_fix_validation.py` (the two
LoRAs, the same file, one generation as the core decides it, blocks in that generation, the JSON and the output),
`compat_fix_hidden.py`, `compat_fix_recipe.py` (schema 5, `LoraFixRecipe`), `compat_fix_result.py` (a LoRA written
without its JSON is said usable), `compat_fix_handoff.py` (`fix_pair` from a `fix_conflict` suggestion, the files a
hand-over replaces, the rows of "Check the pair again"). Qt: `ui/compat_fix_page.py` + `compat_fix_fields.py`; two
hooks of `OperationPage` (`_result_extras`, `_written_changed`) carry the button under the result. The Compatibility
page gets a "Fix conflict" button through `PageContext.use_in_compat_fix` to `MainWindow.use_in_compat_fix` (asks
before replacing other files, refuses while a recipe is read); "Check the pair again" goes through
`PageContext.check_in_compat` to `MainWindow.check_in_compat` and `CompatPage.measure_rows` (LoRAs mode). Guide cards
`guide/texts/{en,it}/compat-fix.toml`, Italian texts `i18n/texts/it/compat_fix.toml`.

Since M4.7a: the Runtime and models window (`ui/runtime_dialog.py`, not modal, made once by
`MainWindow.open_runtime_dialog`, opened by the Settings button through `PageContext.open_runtime`). It does not
install (the launcher and `setup` do): Qt-free `viewmodel/runtime_state.py` (`read_runtime`, read off the window's
thread: places, hardware, `plan_install`, GPU check, models; `setup_advice` says what to run) and
`viewmodel/runtime_models.py` (`model_entries` with the files `model_search` finds, `choice_problem` = the size and
kind check `runtime.model_check.check_model_candidate` shares with `verify_model_file`, the `models link | verify |
download` jobs, `unlink_model`, the answers). `ui/runtime_model_box.py` shows one model (Choose file, Use this,
Unlink, Download only without a link). After a job the window reads again and emits `models_changed`, which
`SettingsPage.refresh_models` follows. `bootstrap.plan.running_app_source` is shared by `setup`, `generate` and the
window. Guide cards `guide/texts/{en,it}/{setup,models}.toml`, Italian texts `i18n/texts/it/runtime.toml`.

Since M4.7b: the Preview page, Image mode (`ui/preview_page.py`, `ui/preview_fields.py`; key `preview`), which runs
`generate` and `generate --check` as jobs. Qt-free parts in `viewmodel/`: `preview_form.py` (`PreviewForm`,
`generate_args`/`generate_job`, the number parsers, `DEFAULTS` read from `preview.request.GenerationRequest`, at most
`MAX_PAGE_LORAS` = 8), `preview_prompt.py` (template `text {PROMPT} text`, trigger words before the prompt, token
estimate against `preview.request.MAX_TEXT_TOKENS`, shared with `runtime_scripts/generate.py`), `preview_formats.py`
(square, landscape, portrait at about 1 MP), `preview_validation.py` (`validate_form`, `prompt_notes`,
`text_encoder_note`; the image file with `cli_generate_output.check_image_destination`), `preview_triggers.py`
(likely triggers of `core.compat_prompt`), `preview_memory.py` (the form in the window's QSettings as checked JSON,
`PageContext.store`), `preview_ready.py` (runtime install steps and the two models, off the thread),
`preview_hidden.py`, `preview_output.py` (the `--out` file of Start, named as `generate` would name it with
`cli_generate_output.resolve_output`), `preview_result.py`. `widgets/lora_list.py` gained `strength_only`, `with_triggers` and
`file_note` in `LoraListSettings`; `widgets/job_progress.py` (progress and Cancel of one job) is shared with the
Runtime and models window; `widgets/image_view.py` shows the image; `JobTracker.submit` returns the job id. Guide
cards `guide/texts/{en,it}/generate.toml` (`generate` moved to the written commands), Italian texts
`i18n/texts/it/preview.toml`.

Since M4.7c: the Grid mode of the same page, which runs `grid` and `grid --check` as jobs. A row of mode buttons
(`ui/widgets/preview_mode_bar.py`; Blocks and Explore off until M4.7d) switches between Image and Grid, the base of
the form staying as it is (`PreviewFields.show_image_file` hides the image file in Grid mode). The axes are
`ui/preview_grid_fields.py` (X, Y, Z: name, values, random seeds, a `widgets/file_list.py` of checkpoints for a model
axis, the blocks and the LoRA of the scale axis, the number of images); the Check and Start jobs, Resume and the
sheets are those of `ui/preview_sheet_run.py` and `ui/preview_sheet_result.py` (see M4.7d1). Qt-free parts:
`viewmodel/preview_grid_form.py` (`GridForm`, `axis_options`, `grid_args`/`grid_job`, the checks of each value in the
words of the page, then `preview.grid_axes.check_axes`), `preview_grid_validation.py` (`validate_grid`),
`preview_grid_result.py` (sheets by `preview.grid_sheet.sheet_names`, `can_resume`, headlines),
`preview_grid_memory.py` (axes and mode in QSettings) and `preview_output.grid_folder` (the folder named with
`cli_generate_output.resolve_grid_folder`). `preview_form.base_options` holds what `generate` and `grid` share. Guide
cards `guide/texts/{en,it}/grid.toml` (`grid` moved to the written commands), Italian texts `i18n/texts/it/grid.toml`.

Since M4.7d1: the Blocks mode of the same page, which runs `blocks` and `blocks --check`. The runs that end with a
sheet share `ui/preview_sheet_run.py` (`SheetMode` says what differs: kinds, job builder, axes, cells, sentences,
the ranking reader; `SheetRun` keeps the last job for Resume) and `ui/preview_sheet_result.py` (`SheetResultBox`:
sheets, Open, Resume, and the ranking table of a block analysis); `ui/preview_sheet_modes.py` builds the Grid and
Blocks modes. `ui/preview_blocks_fields.py` holds "LoRA analysed" (put first in the command), groups, value and, in
Advanced mode, a list of blocks. Qt-free: `viewmodel/preview_blocks_form.py` (`BlocksForm`, `blocks_options`,
`blocks_args`/`blocks_job`, `blocks_cell_count`), `preview_blocks_validation.py`, `preview_blocks_result.py` (reads
`blocks.csv` as outside data, `ranked_rows`, headlines), and the options in `preview_grid_memory.py`
(`preview/blocks-form`). `preview_output.grid_folder` takes the prefix of the command. Guide cards
`guide/texts/{en,it}/blocks.toml` (`blocks` moved to the written commands).

Since M4.7d2: the Explore mode of the same page, which runs `explore` and `explore --check`. `ui/preview_explore_fields.py`
holds the checkpoints to merge (a `widgets/file_list.py`, at most 3, as the Merge page holds; the Checkpoint field is
hidden with `PreviewFields.show_checkpoint`), method, bounds, tries, explore seed ("New seed", filled at Start) and, in
Advanced mode, the new blocks. `SheetMode` gained `prepare`, `stem`, `choices` and `options`, `SheetSubmitted` keeps
the choices and the options of the run, and `SheetResultBox` offers the images with "Save this merge", which calls
`PageContext.use_in_merge` (`MainWindow.use_in_merge` fills the Merge page with `merge_form_for`, asking before
replacing other models). Qt-free: `viewmodel/preview_explore_form.py` (`ExploreForm`, `explore_options`,
`explore_args` with `--merge` as a list of files, `cell_weight_seeds`, `merge_form_for`),
`preview_explore_validation.py`, `preview_explore_result.py`, the options in `preview_grid_memory.py`
(`preview/explore-form`); `jobs/spec.job_args` gained `path_lists` (an option followed by several absolute files);
`preview_form.common_options` is the base without the checkpoint; `validate_form(..., with_checkpoint=False)`. Guide
cards `guide/texts/{en,it}/explore.toml` (`explore` moved to the written commands).

Since M4.7e1: a temporary merge from the Merge page. Its "Try in the Preview" button calls
`PageContext.try_in_preview`; `MainWindow.try_in_preview` checks the Merge form (all but the output) and hands a
`viewmodel/preview_merge.TemporaryMerge` (models, method, `WeightsChoice`, new blocks, block count of model A) to
`PreviewPage.receive_merge`; the output file and the precision of the Merge form do not stop it.
`PreviewForm.merge` holds it (not remembered); `PreviewFields` shows its summary in the place of the Checkpoint field
with "Use a checkpoint". `preview_form.source_parts` gives `--merge A B` and its options to `generate` and `grid`
(`base_options`, the checkpoint only, is what `blocks` takes; `refuse_merge` refuses a merge there); `model_stem` and
`source_name` name files and jobs; `validate_form` checks the models of the merge and compares the LoRAs with model A;
Explore drops it. In Grid mode (Advanced) the axes of the merge (weight, method, preset) take the place of the model
axis; `viewmodel/preview_grid_merge.py` checks their rules against the merge in the words of the page
(`check_merge_axes`), gives the merge the command gets (`merge_for_axes`: no weights with a weight axis) and the line
the page shows about it (`merge_axis_notes`); they are not remembered.

Since M4.7e2: the LoRA hand-overs to the Preview. `CompatPage.send_to_preview` (the pair chosen in the combo) and
`CompatFixPage.send_to_preview` (reference and LoRA written) call `PageContext.loras_in_preview`;
`MainWindow.loras_in_preview` asks before other LoRAs are lost and calls `PreviewPage.receive_loras` (Image mode).
`viewmodel/preview_handoff.py`: `LoraHandoff`, `pair_handoff`, `fixed_handoff`, `lost_loras`, `received` (file and strength, words kept for files already
there or of the LoRA before a fix, places whose words are proposed), `handoff_note` (what was not carried). `LoraList.set_rows(propose=...)`.

Compared with the planned tree in `CLAUDE.md`:

- Missing top-level files: none.
- Missing packages: none (`preview/` and `runtime_scripts/` exist since M3.5a, `library/` since M4.8a,
  `history/` since M4.9a).
- Missing core modules: none (`compat_fix*.py` since M2.9a, its command `compat-fix` since M2.9b). Present under
  `core/`: `arch/`, `io.py`, `io_tensor.py`, `io_tensor_data.py`, `io_write.py`, `precision.py`, `weights*.py`, `safety*.py`, `methods*.py`, `remap_*.py`, `merge_*.py`, `recipe.py`, `recipe_bake.py`, `recipe_lora_merge.py`, `output_destination.py`, `hashing.py`, `analyze*.py`, `lora_delta*.py`, `lora_apply*.py`, `lora_merge*.py`, `lora_rank_rules.py`, `lora_resize*.py`, `lora_extract*.py`, `recipe_lora_extract.py`, `recipe_lora_fix.py`, `lora_output_precision.py`, `lora_analysis*.py`, `lora_training*.py`, `lora_setting.py`, `lora_tag*.py`, `compat*.py`, `lora_findings.py`, `lora_te_plan.py`, `lora_te_split.py`, `source_limits.py`, `lora_format/`, `inspect/`,
  `blockmap/`, `atomic_file.py`, `safe_write.py`, `errors.py`, `jobs.py`, `messages.py`, `escape.py`.
- Missing tests: `tests/fixtures/`.
- `DOCS/milestones.md`, `DOCS/anima-format.md`, `DOCS/CONTRIBUTING.md` exist; `PLAN.md` is at the
  root.

Since M4.7f the folder of the images is in plain sight: `runtime/images_dir.py` (`pictures_dir`,
`images_folder`, `risky_place`), `viewmodel/images_folder.py` (texts, `folder_usage`) and
`ui/widgets/images_folder.py` (`ImagesFolderBar` in the Preview page, `ImagesFolderBox` in Settings). Tests:
`test_runtime_images_dir.py`, `test_viewmodel_images_folder.py`, `tests/e2e/test_images_folder.py`.

The generator draws the noise of ComfyUI (`preview/samplers.py`: `comfy_noise_generator`,
`offset_first_sigma`); `preview/noise_version.py` is written in `grid.json` and in the PNG metadata, and
`preview/grid_folder.py` refuses to resume an unfinished grid that has another noise.

Since M4.8a the LoRA Library exists without a page: the Qt-free package `library/` (`model` = the pydantic
data of `library.json`: `FileFacts` read from a header, `UserData` with `RunRecord` / `FileRecord` anchored by
SHA-256; `facts` = `read_file_facts` through `analyze_lora(read_weights=False)`; `walk` = `find_lora_files`,
folder links followed once, each real file kept once; `runs` = epochs grouped by folder and run name, chosen
epoch, data in force; `scan` = `scan_library` (reuse by size, mtime and `READER_VERSION`, cancel keeps what
was read) and `rebase_scan`; `moves` = `reattach` / `reanchor` by SHA-256; `edit`, `labels_import`, `search`,
`index_file`), the settings field `library_dirs` (`with_library_dir`, `without_library_dir`) and the command
`library [folders | scan | list | show | set | forget | import-labels]` (`cli_library.py`, `_format`,
`_parser`, `_help`). The core reads more of the metadata: `core/lora_network_args.py` (algo, conv_dim,
conv_alpha, dora_wd), `core/lora_bucket_info.py` (buckets in one line), `ss_clip_skip`,
`ss_ip_noise_gamma`, `ss_new_vae_hash`, `modelspec.title`, `modelspec.prediction_type`. Italian texts in
`i18n/texts/it/library.toml`. Tests: `test_library_*.py`, `test_cli_library*.py`,
`test_runtime_settings_library.py`, `test_lora_network_args.py`, `test_lora_bucket_info.py`.

Since M4.8b1 the Library has its page. Index version 2 remembers `scanned_folders` and `scanned_at_ns`.
Qt-free viewmodels: `viewmodel/library_state.py` (`LibraryState`, `read_library`, `status_lines`,
`folders_changed`, `first_scan_wanted`), `library_table.py` (`COLUMNS`, `column_titles`, `type_name`, filter
choices, `Filters`, `table_rows`, `filtered`), `library_detail.py` (`general_rows`, `training_rows`,
`tag_rows`, `epoch_rows`), `library_edit.py` (`UserForm`, `form_for`, `save_form`, `set_choice`,
`waiting_entries`, `forget_waiting`; each reloads `library.json` before it saves), `library_folders.py`
(`add_folder`, `remove_folder`, `scan_job`, `scan_end_text`) and `job_reason.py` (shared with
`runtime_models`). Qt: `ui/library_page.py` (`LibraryPage`: reads and writes through two `BackgroundCall`s,
the scan as a Queue job `library scan`, no write while it runs), `ui/library_detail_view.py`,
`ui/library_user_box.py` (keeps unsaved edits for the same place, asks otherwise), `ui/library_waiting.py`,
`ui/widgets/library_folders.py` (`LibraryFoldersBox` in the Settings page). `PageContext` gains
`change_library_folders`; the window connects `SettingsPage.settings_saved` to `LibraryPage.settings_changed`.
Guide cards `library.limit.*`; Italian texts in `i18n/texts/it/library_page.toml`. Tests:
`test_viewmodel_library_*.py`, `tests/e2e/test_library_page.py` with `library_helpers.py` (a child that runs
the real `library` command).

Since M4.8b2 the Library page hands the selected epoch to other pages and moves epochs to the trash:
`viewmodel/library_handoff.py` (`SendTarget`, `rows_with`, `full_text`), `ui/library_send.py`
(`send_lora`, called by `MainWindow.send_from_library` through `PageContext.send_from_library`),
`ui/library_actions.py` (the buttons), `PreviewFields.add_lora`; `viewmodel/library_trash.py`
(`trash_plan`, `trash_question`, `trash_files` with a move function, `QFile.moveToTrash` in the page).
The Preview LoRA list asks `viewmodel/preview_triggers.found_triggers` (Library words first) through
`LoraListSettings.find_triggers`. The page is split into `ui/library_filters.py` and `ui/library_scan.py`.
Tests: `test_viewmodel_library_{handoff,trash,triggers}.py`, `tests/e2e/test_library_actions.py`.

Since M4.8c the Library keeps the pictures of its LoRAs (`LibraryIndex.pictures`, index version 3):
`library/png_text.py` (`read_png_texts`, bounded), `library/picture_facts.py` (`picture_from_texts`,
`sample_name`, `beside_picture`), `library/pictures_scan.py` (`scan_pictures`, run by `library scan`
after the files, with `_images_dir` in `cli_library.py`), `library/pictures_match.py`
(`pictures_of_run`, `FoundPicture`); `cli_library_pictures.py` (`picture_lines` of `library show`);
`viewmodel/library_pictures.py` (`picture_cards`, `pictures_note`) and `ui/library_pictures_tab.py`
(the Pictures tab of `LibraryDetailView`). Tests: `test_library_{png_text,picture_facts,pictures_scan,
pictures_match}.py`, `test_cli_library_pictures.py`, `test_viewmodel_library_pictures.py`,
`tests/e2e/test_library_pictures.py` (helpers in `tests/unit/picture_helpers.py`).

Since M4.8d1 the Library can ask Civitai about its files by SHA-256 (`LibraryIndex.civitai`, index
version 4; `Settings.civitai_sites` off, com, red or both, off by default): `library/civitai_client.py`
(`fetch_json`, https to civitai.com and civitai.red only, bounded answers, `CheckedRedirects`),
`library/civitai_parse.py` (`facts_from_version`, `with_model`, `not_found`: untrusted answers into
`CivitaiFacts`), `library/civitai_lookup.py` (`look_up` per file and site in order, kept answers reused,
`with_lookup` laid on the index as it is when saving, `civitai_of`, `lookup_targets`, `sites_of`);
`library civitai FILE | --all [--refresh] [--site]` and `library civitai-site [CHOICE]` in
`cli_library.py`, lines in `cli_library_civitai.py`. Tests: `test_library_civitai_{client,parse,lookup}.py`,
`test_cli_library_civitai{,_command}.py` (answers in `tests/unit/civitai_helpers.py`).
In the window (M4.8d2): `viewmodel/library_civitai.py` (`civitai_view`, `civitai_job`, `civitai_end_text`,
`set_civitai_sites`, `use_civitai_words`), `ui/library_civitai_tab.py` (the Civitai tab of
`LibraryDetailView`), `ui/widgets/civitai_sites.py` (Settings), `ui/library_tables.py` (the detail tables);
`ui/library_scan.LibraryJob` runs both the scan and the search in the Queue. Tests:
`test_viewmodel_library_civitai.py`, `tests/e2e/test_library_civitai.py`.

Since M4.9a every run of an operation command is recorded in the History, from the terminal or from the
window (whose jobs run the same command line). `core/run_notes.py` (standard library: `collecting`,
`note_written`, `note_error`, `RunNotes`) learns what a run wrote and printed: `atomic_file.write_atomic`,
`preview/blocks_files.write_file`, `preview/grid_sheet_files.publish` and `preview/run_process.run_child`
(the `IMAGE`, `SHEET`, `DIFF` and `CSV` events of the script) call `note_written`, `cli.print_error` calls
`note_error`. `cli._main` sends the commands of `cli_history_help.RECORDED_COMMANDS` (not a `--check` run)
through `cli_history_record.run_recorded`, which builds the entry and appends it, with only a warning when
it cannot. The Qt-free package `history/`: `model` (`HistoryEntry`, `HistoryFile`, `HistorySource`,
`outcome_of`, `new_entry_id`), `record` (`RunFacts`, `build_entry`, `source_candidates` = the existing
`.safetensors` files named by the parsed arguments, `recipe_hashes` = their SHA-256 from the recipes of the
files written, only for a name that tells one file apart), `journal` (`history.jsonl` in the data folder:
append-only lines `{"v": 1, "entry": ...}` and `{"v": 1, "removed": id}`, rewritten with the newest 10,000
entries past 11,000 lines or 64 MB (at most 48 MB kept, lines of a newer version kept as they are); damaged
and newer lines skipped and counted; made private again when others may read it; `append_entry`,
`remove_entry`, `load_journal`, `Journal`, `HistoryCompactionError`), `journal_lock` (`locked`: flock on
`history.jsonl.lock` around every append and rewrite, not taken on Windows), `search`
(`HistoryQuery`, `search`, `find_entry` by id or a unique start). The command `history [list | search |
show]` (`cli_history.py`, `_format`, `_parser`, `_help`). Italian texts in `i18n/texts/it/history.toml`.
Tests: `test_run_notes.py`, `test_history_{model,journal,record,search}.py`, `test_cli_history{,_record}.py`
(entries in `tests/unit/history_helpers.py`); `tests/conftest.py` points `ANIMA_MERGER_DATA_DIR` at a scratch
folder for every test.

Since M4.9b1 the History page. `history/location.py` (`journal_path_for(settings, platform, environ, home)`,
used by the command line and the window). Qt-free `viewmodel/history_state.py` (`HistoryState` newest first,
`read_history(settings_path)` never creates anything, `note_lines`, `remove_entries`), `history_table.py`
(`COLUMNS`, `column_titles`, `table_rows`/`HistoryRow`, `filtered`, `OUTCOME_CHOICES`, `command_choices`,
`empty_text`), `history_detail.py` (`detail_of` looks at the disk: `FileLine` present or not, folder to
open, first PNG still there, `equivalent_command`/`copyable_command`; `detail_lines`). Qt: `ui/history_page.py`
(`HistoryPage`: four `BackgroundCall`s for the read, the detail, the picture and the removal; read again when
shown, when the worker announces an `outcome`, and with Refresh; multi-row selection, one question before
removing), `ui/history_filters.py` (`HistoryFilterBar`), `ui/history_detail_view.py` (`HistoryDetailView`:
text, picture, Open the folder, Copy the command), `ui/widgets/thumbnail.py` (`thumbnail_image`: a `QImage`
within pixel and byte limits, usable off the window's thread; also used by the Library's Pictures tab).
Guide cards `history.limit.files`, `history.limit.remove`; Italian texts in `i18n/texts/it/history_page.toml`.
Tests: `test_viewmodel_history.py`, `tests/e2e/test_history_page.py`.

Since M4.9b2 an entry can be done again. Qt-free `viewmodel/history_resume.py`: `page_of(command)` (merge,
bake, lora-merge, lora-resize, extract, compat-fix load into their own page), `load_target` (first
`.safetensors` written still there), `grid_resume(entry)` (grid, blocks, explore: the folder from `--out`
or from the images written, `grid.json` read within `MAX_GRID_FILE_BYTES`, plain cell names only, missing
cells counted; adds `--out=` and an explore's `--explore-seed=` before `--` when the line lacks them; a
`--queue` run is left to the terminal) giving `GridResume` or the reason, `resume_question`, `resume_job`,
`resume_title`. `HistoryDetail` gained `load` and `resume` (computed off the window's thread by
`detail_of`). `ui/history_send.py` (`load_into_page`: `load_recipe` of a `MergePage` or `OperationPage`,
refused while that page reads a recipe), called through `PageContext.load_from_history`
(`MainWindow.load_from_history`); `PageContext.show_page` shows the Queue after a resume. `JobSpec.cwd` and
`JobSnapshot.cwd` (optional absolute folder the command runs in, passed to `Popen` by `run_job`, with its
own message when the folder is gone), so a line typed in a terminal with relative paths resumes in its
folder. Guide card `history.limit.again`. Tests: `test_history_resume.py`, `tests/e2e/test_history_again.py`,
folder tests in `test_jobs_{spec,runner,drive}.py`.

Since M4.9c1 files can be added to the History. `HistoryEntry.origin` (`run` | `added`); the journal writes an
added entry as a `"v": 2` line (`ADDED_VERSION`; older apps keep it as a newer line) and a run as before.
Qt-free `preview/png_settings_model.py` (`PictureSettings`, `NamedFile`, `SettingsLora`, `SettingsMerge`,
`Notes` with the value checks of `preview.request`), `preview/png_settings.py` (`picture_settings(texts)`: this
app's JSON first, else `png_parameters.parameters_settings` for A1111/Forge; `read_picture_settings(path)`),
`library/named_files.py` (`KnownFile`, `known_files(index)`, `find_named(wanted, known, folders)` -> `Found`
certo/probabile), `history/add_file.py` (`entry_for_file`, `command_of(recipe)`, `add_files(journal, paths)` ->
`AddOutcome` added/already/refused). `history add FILE...` in `cli_history.py` (`cli_history_record.
current_settings`, `made_journal_path` now public); `cli_history_format.add_lines`, list and show say "added".
Tests: `test_png_settings.py`, `test_named_files.py`, `test_history_add.py`, `test_cli_history_add.py`, journal
version tests in `test_history_journal.py`.

Since M4.9c2 the window adds files and uses pictures. Qt-free `viewmodel/history_add.py` (`library_known`,
`add_to_history` -> `AddReport`, `added_text`) and `viewmodel/preview_picture.py` (`find_picture`, `read_picture`
-> `PictureRead`, `picture_folders`, `picture_form` -> `PictureForm`, `picture_question`). `HistoryQuery.origin`,
`history_table.ORIGIN_CHOICES` and the "added" mark; `HistoryFilterBar.origin_combo`. `HistoryPage.add_files`
(injectable `choose_files`) and `use_picture`; `HistoryDetailView.picture_button` / `picture_clicked`.
`LibraryPicturesTab.preview_button` / `use_in_preview`. `PageContext.picture_in_preview` ->
`MainWindow.picture_in_preview` -> `PreviewPage.receive_picture(path, confirm)` ->
`PreviewFields.receive_picture(form, note)` (`picture_label`). Tests: `test_history_add_window.py`,
`test_preview_picture.py`, `tests/e2e/test_history_added.py`, one more in `test_library_pictures.py`.

Since M4.9d the Library trash question names files that served to make files of this app. Qt-free
`history/dependents.py` (`uses_of(entries, files, exists)` -> `SourceUse(path, made, gone, reliability)`: SHA-256
match certo, same path probabile, finished operations only) and `viewmodel/library_trash_sources.py`
(`read_uses(settings_path, files)` -> `SourcesRead(uses, problem)`, `uses_lines`, `MAX_NAMES`);
`trash_question(plan, uses)`. `LibraryPage.trash` reads the History off the thread (`_sources`,
`is_checking_trash`, `_on_sources`), trash buttons off meanwhile. Card `library.limit.trash-sources`. Tests:
`test_history_dependents.py`, `test_library_trash_sources.py`, three more in `tests/e2e/test_library_actions.py`.

Since M4.10b1 the guide has topics beside the commands (`guide/topics.py`: `TOPICS` = `anima`, `app`, `checks`,
`errors`; a topic holds no option card) and one card per finding code of the safety checks in
`guide/texts/{en,it}/checks.toml`, keyed `checks.<level>.<code with hyphens>`. `guide/findings.py` (Qt-free):
`finding_key(level, code)`, `finding_card(guide, finding)`, `from_finding_reliability`. Tests:
`test_guide_checks.py` reads the level and label of each code from the `warning(...)`/`error(...)` calls of
`core/` with `ast` (codes passed through a variable are in `INDIRECT_CODES`); since M4.10b2 every code has its
card (compat, epochs and fix codes included).
Since M4.10b3 the results of the core jobs keep `findings: tuple[Finding, ...]` (codes such as
`PRECISION_*`, `REMAP_*`, `METADATA_*`, `LORA_ENERGY_LOST`); their `warnings` property gives only the
messages (`safety_types.messages`), which the CLI prints. Test: `test_result_findings.py`.
Since M4.10b4 `--events` has a `finding` event (`cli_op_report.announce`, sent once per code and message by
`cli_events`), parsed as `jobs/events.FindingEvent` and kept in `JobSnapshot.findings` (at most
`MAX_JOB_FINDINGS`, no duplicates). `viewmodel/finding_rows.py` (Qt-free): `FindingRow`, `rows_of_findings`,
`rows_of_events`, `analysis_findings`. `ui/widgets/finding_list.py`: `FindingList`, one row per finding with a
`HelpButton` to its card, on the 8 job pages (through `OperationPage` for five of them) and on the Analysis and
Compatibility pages. Tests: `test_finding_events.py`, `test_viewmodel_finding_rows.py`,
`tests/e2e/test_finding_list.py`.
Since M4.10c1 `guide/error_groups.py` (Qt-free, imports no error class) gives every `AnimaMergerError` a group:
`error_group(error)` walks the MRO against `GROUP_OF` (`module.Class` names) and stops at `NO_CARD` (form and
internal errors); `error_key(group)` is the card, `errors.error.<group>` in `guide/texts/{en,it}/errors.toml`.
Test: `test_error_groups.py`.
Since M4.10c2 `cli.print_error(text, error=exc)` sends an `error` event (`group`, `message`) through
`cli_events.error`; parsed as `jobs/events.ErrorEvent`, kept in `JobSnapshot.errors` (`MAX_JOB_ERRORS`).
`finding_rows.rows_of_job` and `rows_of_error` give the rows; `RecipeSession.failed` carries a recipe error;
Library and History show `error_help` (a `HelpButton`) beside an error. Test: `test_error_events.py`.
Since M4.10d1 `guide/command_line.py` `command_line_of(key, language)` names the argument of an option card as
the command line does (`--method`, `argument PATH`), read from `cli.build_parsers` (lazy, cached); `CardView`
shows it on its own line (`command_line_heading`, `command_line`). The cards of a command with a page speak of
its fields: `test_guide_coverage.py` refuses our `--options` in them (not for `COMMANDS_WITHOUT_PAGE`).
Tests: `test_guide_command_line.py`, `tests/e2e/test_help_card.py`.
Since M4.10d2 every command has its cards (`inspect`, `blockmap`, `recipe`, `gui` too): `PENDING_COMMANDS` is empty.
Since M4.10d3 the topics have their cards: `guide/texts/{en,it}/anima.toml` (5) and `app.toml` (7). Their "?" are
on the Settings page, the Queue page, beside Advanced mode (`MainWindow.modes_help`), under each `ModelPicker`
(`anima.limit.generations`) and in `BlockWeightsWidget` (`anima.limit.blocks`); those widgets take a
`language` callable (default `current_language`). Test: `tests/e2e/test_topic_help_buttons.py`.
Since M4.10d4 every item of "Spiegazioni per l'utente" in `DOCS/milestones.md` has its text in `guide/` (all 91
ticked). New cards: `setup.limit.{data-folder,install,safety,computer}`, `models.limit.states` ("?" beside the
linked models in Settings), `app.limit.recipe` ("?" beside Load recipe... in `OperationPage._build_buttons` and
`MergePage`), `generate.limit.{memory,speed,metadata,exit-codes}`, `grid.limit.{memory,exit-codes}`,
`extract.limit.result` and `<command>.limit.exit-codes` for merge, bake, lora-merge, lora-resize, extract, compat
and compat-fix; many other cards gained a `details` text. Every card key and its label is listed in
`EXPECTED_LABELS` of `tests/unit/test_guide_drift.py`.
