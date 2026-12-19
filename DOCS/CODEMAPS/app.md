Last updated: 2026-12-12

# App codemap - the packages around `core/` and `ui/`

**Scope:** `src/anima_merger/` except `core/` ([core.md](core.md)), `cli_*.py` ([cli.md](cli.md)),
`ui/` and `viewmodel/` ([gui.md](gui.md)). Each package below is Qt-free unless noted.

## Packages at a glance

| Package | Files (with `__init__`) | Lines | Role |
|---------|-------------------------|-------|------|
| `guide/` | 11 | 1038 | explanation cards (TOML data, en and it), reliability labels, error groups, the generated part of the user manual |
| `i18n/` | 5 | 338 | the Italian catalogue of the interface texts, `t`, `tn`, `N_` |
| `jobs/` | 9 | 917 | the job runner: child `--events` process, queue, events |
| `library/` | 19 | 2819 | LoRA Library: index, scan, search, pictures, Civitai lookup |
| `history/` | 9 | 1216 | History journal (`history.jsonl`): entries, search, added files |
| `preview/` | 43 | 6343 | generation requests and commands, grids, blocks, explore, memory |
| `heatmap/` | 14 | 1332 | heat maps as data, terminal text, and the geometry of the GUI maps |
| `runtime/` | 12 | 2153 | data folder, settings file, models, language, Images folder |
| `bootstrap/` | 13 | 2488 | install planner, runner, lock, temporary folder, hardware check, launch of the app, old data, uninstall, menu entry |
| `about/` | 2 | 80 | the notice Before you start (it, en), the license and the credits as package data; acceptance by version in the settings (M5r8) |
| `runtime_scripts/` | 6 | 1145 | run in the runtime venv (torch, sd-scripts, Pillow), not measured |

Top level: `launcher.py` (repository root: the start script, system Python and standard library only; after
the version check it imports `bootstrap/launch.py`), `main.py` (the window, see [gui.md](gui.md)), `display.py`
(can the app open a window).

## Dependency direction

Verified on the `from anima_merger.X` import lines of each package:

| Package | Imports (package: number of import lines) |
|---------|-------------------------------------------|
| `core` | i18n: 1 (no Qt) |
| `i18n` | core: 1, runtime: 2 |
| `runtime` | core: 24, i18n: 4 |
| `bootstrap` | core: 14, runtime: 7 |
| `guide` | core: 6, cli (command names, lazily): 1 |
| `heatmap` | core: 9, i18n: 7 |
| `jobs` | core: 7, i18n: 4, bootstrap: 1 |
| `library` | core: 33, runtime: 4, i18n: 5, preview: 1 |
| `history` | core: 16, library: 3, preview: 2, runtime: 5, i18n: 4 |
| `preview` | core: 66, preview: 88, runtime: 6, bootstrap: 3, library: 1, i18n: 2 |
| `runtime_scripts` | preview: 30, core: 4 |
| `viewmodel` | every package above, `ui` never; `cli_*` modules: 57 imports (shared parsers and formats) |
| `ui` | viewmodel: 247, jobs: 33, i18n: 72, core: 34, library, runtime, preview, heatmap, guide, history |

Rules visible in the code:

- Nothing outside `ui/` and `main.py` imports PySide6. `main.py` is the only file outside `ui/` that
  does, apart from a comment in `bootstrap/plan.py`.
- Stdlib-only modules, because the launcher runs them before the venv exists: `runtime/data_dir.py`,
  `runtime/data_dir_access.py`, `runtime/paths.py`, `bootstrap/lock.py`, `core/file_lock.py`.
- `jobs/` is the only path from the GUI to an operation: the GUI never imports the operation code to
  run it. The child is `python -I -X utf8 -m anima_merger --events`.
- `core/child_output.py` (`LineSplitter`, `clean_line`) is the line reader shared by `jobs/`,
  `bootstrap/runner.py` and `preview/run_process.py`.

## guide/ - explanation cards

Data: `guide/texts/{it,en}/<topic>.toml`, 27 files per language, 443 `[[card]]` tables each, read as a
whole once per language. Topics: one file per command, plus `anima`, `app`, `checks`, `errors`
(`topics.py`: `TOPICS`). A card is data: the window and the terminal show the same text.

| Module | Purpose | Main names |
|--------|---------|------------|
| `card.py` | schema of one card: `kind` (option, limit, warning, error), `reliability`, values | `Card`, `CardValue`, `Kind`, `Reliability`, `weakest`, `RELIABILITY_ORDER` |
| `loader.py` | reads the TOML of a language, checks it, cached | `load_guide`, `read_guide`, `available_languages`, `Guide` |
| `labels.py` | reliability labels: link with the core labels, text per language | `reliability_text`, `core_reliability`, `from_core_reliability` |
| `present.py` | a card as the lines a window shows; a missing card is a message, not an error | (functions in the module) |
| `command_line.py` | the name of the argument a card explains | (functions in the module) |
| `error_groups.py` | groups of errors, each explained by one card; errors without a card | `GROUPS`, `GROUP_OF`, `NO_CARD`, `error_group` |
| `findings.py` | the card of a finding of the safety checks | (functions in the module) |
| `topics.py` | the topics that belong to no command | `TOPICS`, `ANIMA`, `APP`, `CHECKS`, `ERRORS` |
| `errors.py` | `GuideError` and subclasses | `UnknownGuideLanguage`, `UnknownGuideKey`, `MalformedGuideFile` |
| `manual.py` | the option cards of a page as Markdown, put between two markers of a manual page; which pages are out of date | `render_options`, `splice_generated`, `pages_out_of_date`, `MANUAL_START`, `MANUAL_END`, `MANUAL_LANGUAGES`, `ManualError` |

User manual: `DOCS/manual/{en,it}/`, one Markdown file per page of the window (named after the page keys of
`ui/pages.py`) plus `index.md`, `runtime.md`, `problems.md`, `command-line.md`. The text above the markers is
written by hand; the part between them is generated from the option cards by `tools/manual.py`, which builds
the real window offscreen and reads the cards of each page (`ui/manual_keys.py`). `tools/manual.py --check`
writes nothing and exits 1 when a page is out of date; `tests/e2e/test_manual_drift.py` fails in that case.
After changing an option card, run `.venv/bin/python tools/manual.py`.

Reliability labels (a card gets the weakest label of its claims): `certo` (known), `probabile` (known to
work elsewhere or read from other code), `da_verificare` (not yet checked on Anima; shown as "da verificare
su Anima"). The English display of the labels uses the same words (`labels.py`, `_DISPLAY`).

Tests: `test_guide_coverage.py` (every option and positional argument of `cli.build_parsers()` has a card
in both languages), `test_guide_drift.py` (the cards follow the code constants), `test_guide_card.py`,
`test_guide_loader.py`, `test_guide_labels.py`, `test_guide_present.py`, `test_guide_checks.py`,
`test_guide_command_line.py`.

## i18n/ - interface texts

- Source language: English, in the code (`t("...")`, `N_("...")`). No English catalogue is needed.
- Catalogue: `i18n/texts/it/*.toml`, 23 files named by area (`merge.toml`, `library_page.toml`,
  `preview.toml`, `runtime.toml`, ...), about 1,700 `[[text]]` entries (`source` = English, `text` = Italian)
  and 29 `[[plural]]` entries.
- Plurals: `tn(singular, plural, count)`; `plurals.py` (`PluralRule`) gives the forms of each language.
- Placeholders must match the source (`{name}`), checked when the catalogue is read.

| Module | Purpose | Main names |
|--------|---------|------------|
| `__init__.py` | the language of the window, set once at start | `t`, `tn`, `N_`, `set_language`, `current_language` |
| `catalogue.py` | reads and checks a catalogue; a text the catalogue lacks shows in English | `read_catalogue` |
| `model.py` | the shapes: catalogue, plural text, placeholders | `Catalogue`, `PluralText`, `placeholders`, `empty_catalogue`, `texts_root` |
| `plurals.py` | plural rule per language | `PluralRule` |
| `errors.py` | `I18nError` and subclasses | `UnknownLanguage`, `MalformedCatalogue` |

Language choice: `runtime/language.py` (`it` or `en`, from the settings or the system locale).
Tests: `test_i18n.py`, `test_i18n_catalogue.py` (guard: no missing entry), `test_i18n_runtime_messages.py`.

## jobs/ - the job runner (no Qt)

A job is a `JobSpec` (a label and the argument tuple of one `anima-merger` command). The runner starts it
as a child process with an argument list, no shell, no stdin, a cleaned environment and its own process
group. Cancel sends SIGINT, then SIGTERM, then SIGKILL. The result is the real exit code: finished (0),
cancelled (130 or a cancel request), failed (other codes, with the last stderr lines). The window side
(threads, one job at a time) is in [gui.md](gui.md).

| Module | Purpose | Main names |
|--------|---------|------------|
| `spec.py` | the job and its command line (`job_args`, `job_command`); an equivalent command for display only | `JobSpec`, `InvalidJobSpec`, `job_args`, `job_command`, `equivalent_command`, `copyable_command` |
| `runner.py` | runs one child, reads its stdout (events) and stderr (raw lines) | `run_job`, `run_command`, `JobResult`, `JobOutcome` |
| `events.py` | the events of the child as typed values | `LineEvent`, `ProgressEvent`, `FindingEvent`, `ErrorEvent`, `ExitEvent`, `RawLineEvent`, `parse_stdout_line`, `stderr_line` |
| `queue.py` | the jobs: waiting, running, ended; locked | `JobQueue`, `JobSnapshot`, `JobStatus`, `JobQueueError` |
| `drive.py` | runs the next waiting job to its end | `run_next` |
| `coalesce.py` | batches the events for the window | `EventCoalescer`, `EventBatch` |
| `display.py` | words and numbers for a job | `status_text`, `detail_text`, `progress_text`, `human_size`, `phase_text` |
| `selection.py` | which job the Queue selects | `job_to_select` |

The child side is `cli_events.py` (outside this package): stdout lines are JSON objects with `"v": 1`
and a `type` of `line`, `progress`, `finding`, `error` or `exit`.

## library/ - the LoRA Library

Data: `library.json` in the data folder (`index_file.py`, read back as untrusted input, locked
around each change with `core/file_lock.py`). The Library
scans the folders the user chose in Settings; it reads only the `.safetensors` headers and the PNG text
chunks of the pictures.

| Group | Modules | What they do | Main names |
|-------|---------|--------------|------------|
| Model | `model.py` | the data kept in the index | `FileFacts`, `TagEntry`, `PictureFacts`, `PictureLora`, `DeclaredSetting`, `CivitaiFacts` |
| Index | `index_file.py` | read and write `library.json` | `load_index`, `save_index`, `index_lock`, `index_path_for`, `InvalidLibraryIndex` |
| Scan | `scan.py`, `walk.py`, `facts.py`, `named_files.py` | find LoRA files, read their facts, bring the index up to date; find a model or LoRA a picture or recipe names | `scan_library`, `ScanOutcome`, `find_lora_files`, `read_file_facts` |
| Trainings | `runs.py`, `search.py`, `edit.py`, `moves.py`, `labels_import.py` | group files by training and epoch; search; the user's changes (data, chosen epoch, cover of a training); a moved file follows its data; import of a types file | `search`, `LibraryQuery`, `reattach`, `reanchor`, `import_labels` |
| Pictures | `picture_facts.py`, `pictures_scan.py`, `pictures_match.py`, `png_text.py` | the samples and generated pictures beside a LoRA; PNG text chunks without decoding the image | `scan_pictures`, `pictures_of_run`, `read_png_texts` |
| Civitai (only when the user turns it on) | `civitai_client.py`, `civitai_lookup.py`, `civitai_parse.py` | ask Civitai about a file by SHA-256; the answer is untrusted data | `look_up`, `CivitaiFacts` |
| Civitai info files (after a scan, no network) | `civitai_info.py` | read the `name.civitai.info` other programs leave beside a LoRA; a search of this app wins | `read_civitai_infos`, `CivitaiFacts.source` |
| Civitai images (during a search) | `civitai_images.py`, `civitai_images_fetch.py` | up to 4 images of a found file within the level limit, downloaded into `library/civitai-images/<sha256>/` of the data folder, deleted when no longer wanted | `wanted_images`, `fetch_images`, `prune_images`, `saved_images`, `CivitaiImage` |
| Civitai images among the pictures of a training | `civitai_pictures.py` | the saved images as `FoundPicture` (kind `civitai`, with their level), after those beside the files; the cover may take them | `run_pictures`, `file_civitai_pictures` |

Tests: `test_library_*.py` (unit), `tests/e2e/test_library_*.py` (window).

## history/ - the History

Data: `history.jsonl` in the data folder (`location.py`: `journal_path_for`). The commands listed in
`cli_history_help.RECORDED_COMMANDS` add one entry when they end (`cli_history_record.py`, loaded by `cli.py`
only then, because it needs pydantic; `record.py` builds the entry from `core/run_notes.py`). The journal
is locked around each change (`core/file_lock.py`), is compacted when it grows, and is read back as untrusted
input (`journal.py`).

| Module | Purpose | Main names |
|--------|---------|------------|
| `model.py` | one entry: the command, its outcome, the files it read and wrote, its sources | `HistoryEntry`, `HistoryFile`, `HistorySource`, `Outcome`, `Origin`, `new_entry_id`, `outcome_of` |
| `journal.py` | read, append, compact `history.jsonl` | `MAX_ENTRIES`, `MAX_JOURNAL_BYTES`, `HistoryJournalError`, `HistoryCompactionError` |
| `record.py` | the entry of one run, from what the run noted | `RunFacts`, `build_entry` |
| `search.py` | filters, a text, one entry by id | (functions in the module) |
| `add_file.py` | adds a model or picture made before the History, or by another program | `AddOutcome`, `FileNotAddable`, `command_of` |
| `dependents.py` | which entries used a file as a source | (functions in the module) |

Tests: `test_history_*.py` (unit), `tests/e2e/test_history_*.py` (window).

## preview/ - generation, grids, blocks, explore (no Qt)

The images are made by `runtime_scripts/generate.py` in the runtime venv. This package builds the
request and the command, reads the child's lines, fits the memory, and writes the grid folder. Nothing
here loads torch, except `samplers.py` and `merge_source.py`.

| Group | Modules | Main names |
|-------|---------|------------|
| Request and command | `request.py`, `command.py`, `run_process.py`, `script_run.py`, `output_name.py`, `noise_version.py` | `MAX_LORAS`, `MAX_STEPS`, `generation_launch`, `Launch`, `ChildStartError`, `KILL_GRACE_S` |
| Picture settings | `image_metadata.py`, `png_parameters.py`, `png_settings.py`, `png_settings_model.py` | `ImageMetadata`, `PARAMETERS_KEY`, `SETTINGS_KEY` (settings read back from a PNG, each value checked) |
| Refused checkpoints | `connector.py` | `refuse_connector`, `ConnectorNotSupported` (the Semantic Connector of Anima-3.8B v1.1) |
| Temporary merge | `merge_build.py`, `merge_job.py`, `merge_source.py` | `MergeJob`, `MergeJobError`, `stamps_of` |
| Memory | `gpu_memory.py`, `memory_plan.py`, `profile_choice.py`, `vram_profile.py` | `usable_profiles`, `MemoryBudget`, `ProfileNeed` (profiles lighter in VRAM when the card is short) |
| LoRA | `lora_keys.py`, `lora_block_scale.py`, `scale_axis.py` | `lora_block_scale` (scale of some blocks), `scale_axis` (grid axis of the scale) |
| Grid | `grid_axes.py`, `grid_cells.py`, `grid_command.py`, `grid_script.py`, `grid_folder.py`, `grid_job.py`, `grid_lock.py`, `grid_queue.py`, `grid_estimate.py` | `GridJob`, `GridJobCell`, `GridLock`, `GridBusy`, `parse_queue_text`, `grid_job_of` (grid folder: `grid.json`) |
| Sheets | `grid_sheet.py`, `grid_sheet_layout.py`, `grid_sheet_files.py`, `grid_sheet_job.py` | summary sheet as data: names, labels, header, cell files |
| Blocks | `block_ranges.py`, `blocks_cells.py`, `blocks_files.py`, `blocks_scores.py` | the blocks of `blocks`, the difference cells, scores and their texts |
| Explore | `explore_cells.py`, `explore_files.py`, `explore_seeds.py` | cells with random weights from an explore seed; `explore.txt` |

Tests: `test_preview_*.py` (unit), `tests/e2e/test_preview_*.py` (window).

## heatmap/ - heat maps (no Qt)

A heat map is data (values per block and part, a title, a unit, a legend). The same data is drawn as text
in a terminal, or by the window with the geometry of `view.py`.

| Module | Purpose | Main names |
|--------|---------|------------|
| `model.py` | the data of a map | `Heatmap`, `Reading`, `HeatRow`, `Legend`, `Mode`, `ScaleKind` |
| `levels.py` | values to small whole levels (same for colour and characters) | (functions in the module) |
| `palette.py` | colours readable without telling red from green | (constants in the module) |
| `render.py` | the map as lines of text | `BARS`, `MISSING`, `EQUAL` |
| `terminal.py` | colour support: NO_COLOR, tty, TERM, COLORTERM; width | (functions in the module) |
| `view.py` | geometry for a window: grid layout, cell rectangles, colour of a level | `GridLayout`, `grid_layout`, `cell_rect`, `cell_fill`, `cell_at` |
| `build_*.py` | the maps of `analyze` (checkpoint, LoRA), `compare`, `compat`, `compat --epochs` | `build_checkpoint.py`, `build_lora.py`, `build_compare.py`, `build_compat.py`, `build_epochs.py`, `build_common.py` |
| `errors.py` | the package's expected failures, each with what to do | (classes in the module) |

Tests: `test_heatmap_*.py`; the widget is `ui/widgets/heatmap_view.py` ([gui.md](gui.md)).

## runtime/ - data folder, settings, models, language

| Module | Purpose | Main names |
|--------|---------|------------|
| `data_dir.py` | the data and config folders: `data` (and `data/config`) in the folder of the app when the launcher sets `ANIMA_MERGER_HOME`, the system folders otherwise; `ANIMA_MERGER_DATA_DIR` overrides (stdlib only) | `APP_DIR_NAME`, `APP_HOME_ENV`, `DATA_DIR_ENV`, `SETTINGS_FILE_NAME`, `system_data_dir`, `check_app_home_writable`, `DataDirError` |
| `cache_env.py` | the variables that keep the caches of pip, HuggingFace, torch, triton, CUDA and XDG in `data/cache` (stdlib only) | `cache_environment` |
| `data_dir_access.py` | makes the data folder ready; who may write in it (stdlib only) | `prepare_data_dir`, `check_data_dir_access` |
| `paths.py` | the layout: `venv/`, `sd-scripts/`, `models/`, `markers/`, `generated/`, `work/`, `logs/` (stdlib only) | `RuntimePaths`, `create_folders` |
| `settings.py` | the settings file, validated as untrusted input (strict frozen pydantic models) | `Settings`, `LinkedModel`, `load_settings`, `save_settings`, `with_linked_model`, `with_data_dir`, `with_civitai_sites`, `with_civitai_images`, `with_output_dir`, `SettingsError` |
| `recent_files.py` | `recent.json` beside the settings file: the last 10 checkpoints and 10 LoRAs chosen, untrusted input too | `RecentFiles`, `load_recent`, `remember_file`, `clear_recent`, `RecentFilesError` |
| `weight_presets.py` | `weight_presets.json` beside the settings file: the block weights saved by name, each for its block count | `SavedPreset`, `load_presets`, `new_preset`, `save_preset`, `delete_preset`, `WeightPresetError` |
| `private_json.py` | writes the two files above, private to the user | `save_private_json` |
| `settings_edit.py` | what the Settings page does with the settings | (functions in the module) |
| `language.py` | the language of the explanations and the window | `Language`, `language_from_locale`, `effective_language`, `language_of_settings_file` |
| `model_catalog.py` | the model files the previews need: name, size, SHA-256 | `CatalogModel`, `catalog_model`, `UnknownModel` |
| `model_check.py` | checks that a file is a catalog model (size first, then SHA-256) | `verify_model_file`, `model_state`, `file_facts`, `model_link` |
| `model_search.py` | looks for model files the user already has (proposals only) | `find_candidates`, `search_roots`, `real_path` |
| `model_download.py` | downloads a catalog model from Hugging Face, when the user asks | `source_url`, `is_hugging_face_url`, `ModelDownloadError`, `CHUNK_BYTES` |
| `images_dir.py` | where the generated images go; places that would hide or delete them | `pictures_dir`, `images_folder`, `risky_place`, `RiskyPlace` |

Tests: `test_runtime_*.py` (unit), `tests/e2e/test_runtime_dialog.py`, `test_images_folder.py`.

## bootstrap/ - install and launch

The launcher (`launcher.py`) runs with the system Python. It finds the data folder (`data` beside it),
offers to copy the data of an earlier version, installs what is
missing into `venv/` and starts the app from the venv. The planner decides which steps are missing;
each step writes a marker with a version hash, so a version change repeats only what it needs.

| Module | Purpose | Main names |
|--------|---------|------------|
| `plan.py` | the steps still missing, and the problems that stop them (no run); runtime versions pinned by `runtime-constraints.txt` | `plan_install`, `InstallPlan`, `InstallStep`, `SD_SCRIPTS_COMMIT`, `EXTRA_PACKAGES`, `CONSTRAINTS_FILE` |
| `runner.py` | runs the steps one after the other (removing `remove_first` before each) and reports their output | `run_plan`, `StepStarted`, `OutputLine`, `InstallError`, `StepFailed`, `PlanNotReady` |
| `session.py` | one installation from start to end: checks, lock, log | `prepare`, `install`, `InstallOutcome` |
| `launch.py` | the launcher's work: complete the runtime, then start the app from the venv; desktop notices without a terminal | `launch`, `app_command`, `desktop_notice` |
| `lock.py` | one installation at a time in a data folder (stdlib only) | `install_lock`, `SetupAlreadyRunning` |
| `install_temp.py` | the temporary folder of an installation, `tmp` in the data folder, emptied at the start and removed at the end (stdlib only) | `install_temp_folder`, `temp_environment`, `TEMP_VARIABLES` |
| `hardware.py` | NVIDIA cards, memory, free disk, as warnings | `Hardware`, `Gpu`, `parse_nvidia_smi`, `detect_gpus` |
| `tools.py` | a Python able to create the venv, and git | `find_python`, `find_git` |
| `old_data.py` | finds, copies (paths rewritten) and removes the data an earlier version left in the system folders (stdlib only) | `find_old_data`, `copy_old_data`, `remove_old_data`, `tool_caches`, `OldData`, `OldDataError` |
| `old_data_prompt.py` | the launcher's question about them and `--move-old-data`, `--start-fresh`, `--remove-old-data` (stdlib only) | `settle_old_data`, `remove_command`, `Console`, `OPTIONS` |
| `uninstall.py` | `--uninstall`: lists, asks for the word delete, removes the app, its data and its menu entry, names the user's folders (stdlib only) | `plan_uninstall`, `uninstall_command`, `external_folders`, `remove_path`, `APP_ITEMS`, `UninstallError` |
| `menu_entry.py` | `--add-to-menu`: the desktop entry in `~/.local/share/applications`, Linux only, never over a file of others (stdlib only) | `add_to_menu`, `entry_text`, `menu_entry_path`, `our_entry`, `ICON_FILE`, `MenuEntryError` |

Tests: `test_bootstrap_*.py` (unit), `tests/integration/test_bootstrap_real_venv.py`.

## runtime_scripts/ - run in the runtime venv

These run only in the runtime venv (torch, sd-scripts, Pillow). They hold the calls into those
libraries; what can be checked without them is in `preview/`. Coverage omits this package
(`pyproject.toml`).

| Module | Purpose |
|--------|---------|
| `generate.py` | one image with Anima and optional LoRAs, fitted to the free GPU memory; `inference_args`, `encode_texts` |
| `generate_grid.py` | the images of a grid in one process, fitted to the free GPU memory |
| `make_sheet.py` | the sheets of a finished grid, without loading a model |
| `sheet_draw.py` | the summary sheets drawn with Pillow, written as JPEG |
| `blocks_draw.py` | the Pillow part of `blocks`: read the cells, score them, write the difference images |

Tests: `test_runtime_scripts_*.py` with fake torch, sd-scripts and Pillow modules (`fake_pillow.py`).

## Related areas

- [INDEX.md](INDEX.md): overview, entry points, checks.
- [core.md](core.md): the operations these packages call.
- [cli.md](cli.md): the commands and the `--events` mode.
- [gui.md](gui.md): `ui/` and `viewmodel/`, the job flow from the window.
- [tests.md](tests.md): test layout and counts.
