Last updated: 2026-12-12

# GUI codemap - `ui/` and `viewmodel/`

**Entry points:** `main.py::run_gui` (the `gui` command, or `anima-merger` alone when a display is
available, `cli.py`), `main.py::create_window`, `ui/main_window.py::MainWindow`,
`ui/pages.py::PAGES` (the 14 pages, in sidebar order).

## Rules

- Only `ui/` and `main.py` import PySide6. `viewmodel/` is Qt-free: frozen data and pure functions,
  tested without a window (`tests/unit/test_viewmodel_*.py`, 91 files).
- `viewmodel/` never imports `ui/`. It imports `jobs/`, `i18n/`, `guide/`, `library/`, `preview/`,
  `history/`, `heatmap/`, `runtime/`, `bootstrap/` and `core/` (see the dependency table in
  [app.md](app.md) and [INDEX.md](INDEX.md)).
- Operations never run inside the window's process: a job is a `JobSpec` (an argument list) given to
  `JobWorker`, which runs `python -I -X utf8 -m anima_merger --events ...` as a child process.
- `ui/` imports `core/` only for quick reads and constants: `sha256_of_file` (recipe sources),
  `inspect_file` (a file in a thread), `GENERATIONS`, `PRESETS`, `BlockWeights`, `method_info`,
  `AnimaMergerError`, `Cancelled`.
- Texts: English is the source. `t()` and `tn()` translate at display time, `N_()` marks a text kept
  in a constant (see [app.md](app.md), `i18n/`).

## Architecture

```
MainWindow (ui/main_window.py): sidebar, page stack, hand-overs, QSettings
  |  builds each PageSpec of PAGES (ui/pages.py) with a PageContext
  v
Page (ui/<op>_page.py)  --- OperationPage subclass, or its own QWidget
  |  fields: ui/<op>_fields.py (OperationFields, registered in ModeController)
  |  FormGate (ui/form_gate.py) -> DebouncedCheck (off the window thread)
  v
viewmodel/<op>_form.py       frozen form, parse_* of the values
  -> viewmodel/<op>_validation.py + form_checks.py    -> FormProblem tuple (what, where, what to do)
  -> viewmodel/<op>_form.py::<op>_args / <op>_job     -> tuple[str, ...] / JobSpec (jobs/spec.py)
  v
JobTracker.submit (ui/job_tracker.py) -> JobWorker.submit (ui/job_worker.py)
  |  one QThread per job: jobs/drive.py::run_next -> jobs/queue.py
  v
jobs/runner.py::run_job    subprocess, argument list, no shell, own process group
  |  python -I -X utf8 -m anima_merger --events <args>   (cli.py -> cli_events.py)
  v  stdout: one JSON object per line
jobs/events.py  LineEvent | ProgressEvent | FindingEvent | ErrorEvent | ExitEvent
  |  jobs/coalesce.py (EventCoalescer): batched every REFRESH_MS on the window's thread
  v
JobTracker lines and end -> page: viewmodel/<op>_result.py (words), ui/widgets/log_view.py,
  finding list (ui/widgets/finding_list.py), recipe (viewmodel/<op>_recipe.py, ui/recipe_session.py)
```

Exit: the job's result is decided by the real exit code (`jobs/runner.py`), not by the `exit` event.

## Window and shared parts (`ui/`)

| Module | Purpose | Main names |
|--------|---------|------------|
| `main_window.py` | sidebar (`widgets/page_buttons.py::PageButtons`) and page stack; hand-overs between pages; size, position and last page in QSettings; close asks when jobs run | `MainWindow`, `ask_to_stop_jobs`, `close_question_text` |
| `pages.py` | the registry: one `PageSpec` per page (key, title, summary, factory) | `PageSpec`, `PageContext`, `PAGES`, `PAGE_KEYS` |
| `placeholder_page.py` | page shown for a spec without a factory | `PlaceholderPage` |
| `operation_page.py` | base of the operation pages: check, start, result, recipe; hooks `_compute`, `_submission`, `_check_headline`, `_start_headline`, `_recipe_kind` | `OperationPage`, `OperationFields` |
| `form_gate.py` | the check of a form and what it says about the run buttons (`blocker`) | `FormGate` |
| `debounced_check.py` | runs a form check off the window's thread, debounced | `DebouncedCheck` |
| `job_tracker.py` | a page's jobs: submit, lines, end; keeps run buttons off while one runs | `JobTracker`, `JobEnd`, `RunButton`, `set_run_state` |
| `job_worker.py` | the queue on the window: `submit`, `cancel`, `remove_finished`, `shutdown`; one `QThread` per job | `JobWorker`, `WorkerClosed`, `REFRESH_MS` |
| `recipe_session.py` | load a recipe into a form in a background call; hash-check its sources | `RecipeSession` |
| `recipe_dialog.py` | dialog showing a recipe | `RecipeDialog` |
| `background_call.py` | a call off the window's thread, its result back on it | `BackgroundCall`, `wait_for_calls` |
| `page_texts.py` | texts shared by the operation pages (tips, unexpected-reading text) | `problem_text`, `check_tip` |
| `rank_rule_widgets.py` | the rank rule controls of Resize LoRA and Extract LoRA | `RankRuleWidgets` |
| `language_setup.py` | language of the window, fixed at start; Qt's own texts too | `setup_language` |
| `gc_guard.py` | Python garbage collection only on the main thread | `install_main_thread_gc` |
| `interrupt.py` | Ctrl+C in the launching terminal quits cleanly | `install_interrupt_handler` |
| `app_icon.py` | the window icon | `app_icon` |

## Pages (`PAGES`, sidebar order)

In the sidebar the pages are buttons in groups (`PageSpec.group`): Models (Merge to Convert and
remap), Checks (Analysis to Preview), Archive (Library, History, Queue), and Settings alone.

| Sidebar title | Key | Page and field modules (`ui/`) | Viewmodel (`viewmodel/`) |
|---------------|-----|-------------------------------|--------------------------|
| Merge | `merge` | `merge_page.py` (`MergePage`), `merge_fields.py` (`MergeFields`) | `merge_form`, `merge_validation`, `merge_recipe`, `merge_result`, `merge_choices`, `merge_bounds`, `merge_hidden` |
| Bake LoRA | `bake` | `bake_page.py`, `bake_fields.py` | `bake_form`, `bake_validation`, `bake_recipe`, `bake_result`, `bake_hidden` |
| Merge LoRA | `lora-merge` | `lora_merge_page.py`, `lora_merge_fields.py` | `lora_merge_form`, `lora_merge_validation`, `lora_merge_recipe`, `lora_merge_result`, `lora_merge_generations`, `lora_merge_hidden` |
| Resize LoRA | `lora-resize` | `lora_resize_page.py`, `lora_resize_fields.py`, `rank_rule_widgets.py` | `lora_resize_form`, `lora_resize_validation`, `lora_resize_recipe`, `lora_resize_result`, `lora_resize_hidden`; `rank_numbers` |
| Extract LoRA | `extract` | `lora_extract_page.py`, `lora_extract_fields.py` | `lora_extract_form` (`lora_extract_args`), `lora_extract_validation`, `lora_extract_recipe`, `lora_extract_result`, `lora_extract_hidden` |
| Convert and remap | `convert` | `convert_page.py`, `convert_fields.py` | `convert_form` (`convert_args`), `convert_choices`, `convert_validation`, `convert_result`, `convert_unavailable`, `convert_hidden` |
| Analysis | `analysis` | `analysis_page.py`, `analysis_fields.py` | `analysis_form`, `analysis_run` (`analyze_file`, `compare_files`), `analysis_failure` |
| Compatibility | `compatibility` | `compat_page.py`, `compat_fields.py`, `epochs_fields.py`, `epochs_result.py` (`EpochsResultView`) | `compat_form`, `compat_run`, `epochs_form`, `epochs_run`, `lora_row_checks`, `lora_target_checks` |
| Fix conflict | `compat-fix` | `compat_fix_page.py`, `compat_fix_fields.py` | `compat_fix_form` (`compat_fix_args`), `compat_fix_validation`, `compat_fix_recipe`, `compat_fix_result`, `compat_fix_handoff`, `compat_fix_hidden` |
| Preview | `preview` | `preview_page.py`, `preview_fields.py`, `preview_blocks_fields.py`, `preview_explore_fields.py`, `preview_grid_fields.py`, `preview_sheet_modes.py`, `preview_sheet_run.py`, `preview_sheet_result.py` | `preview_form` (`generate_args`), `preview_grid_form` (`grid_args`), `preview_blocks_form`, `preview_explore_form`, `preview_picture`, `preview_handoff`, `preview_merge`, `preview_memory`, `preview_grid_merge`, `preview_*_result`, `preview_*_validation`, `preview_connector` |
| LoRA Library | `library` | `library_page.py` and its parts, below | `library_state`, `library_table`, `library_detail`, `library_edit`, `library_trash`, `library_trash_sources`, `library_civitai`, `library_civitai_images`, `library_pictures`, `library_cover`, `library_folders`, `library_handoff`, `library_epochs_handoff` |
| History | `history` | `history_page.py`, `history_detail_view.py`, `history_filters.py`, `history_send.py` | `history_state`, `history_table`, `history_detail`, `history_add`, `history_resume` |
| Queue | `queue` | `queue_page.py` (`QueuePage`) | `job_reason`; `jobs/selection.py` |
| Settings | `settings` | `settings_page.py` (`SettingsPage`, tabs General, Preview models, Folders and recent files, Library and Civitai; `show_tab`), `runtime_dialog.py`, `runtime_model_box.py` | `runtime_state`, `runtime_models`, `images_folder`, `output_folders`, `runtime/settings_edit.py`, `runtime/recent_files.py` |

Parts of the page groups:

- **Preview sheets** (`preview_sheet_*.py`): `SheetMode`, `SheetRun`, `SheetSubmitted` (run of the
  Blocks, Explore and Grid modes), `SheetResultBox` (the images, "Save this merge").
- **LoRA Library** (`library_*.py`): `library_user_box.py` (`LibraryUserBox`), `library_scan.py`
  (`LibraryJob`), `library_waiting.py`, `library_actions.py` (`LibraryActions`: `send_bar`, `epoch_bar`), `library_filters.py`,
  `library_tables.py`, `library_detail_view.py` (`LibraryDetailView`: cover beside the title, epoch drop-down, tabs from Your data), `library_civitai_tab.py`,
  `library_pictures_tab.py` (Use as cover, Automatic cover), `library_send.py` (`send_lora`, `send_epochs`: Analyze all epochs).
- **History**: `history_send.py` (Load into the page), `history_filters.py` (`HistoryFilterBar`),
  `history_detail_view.py` (`HistoryDetailView`).
- **Runtime and models window**: `runtime_dialog.py` (`RuntimeDialog`), opened by
  `MainWindow.open_runtime_dialog` and handed to Settings and Preview as `PageContext.open_runtime`;
  `runtime_model_box.py` (`ModelBox`); `viewmodel/runtime_state.py` (`read_runtime`, read off the window's
  thread; installs nothing).
- **Before you start and Information** (M5r8b): `notice_dialog.py` (`NoticeDialog`, `ensure_notice`:
  called by `main.start_gui` before the window; Accept saves `accepted_notice` through `about.notice`,
  Exit returns 0 and writes nothing; a save that fails shows why and stays); `about_dialog.py`
  (`AboutDialog`, tabs Information, License, Credits), opened by the Information button under the
  page list (`MainWindow.about_button`, `open_about_dialog`, made once and kept).

## Hand-overs between pages

`PageContext` (`pages.py`) gives a page callbacks that `MainWindow` implements, so pages never know
each other:

| Callback | Moves | Implemented by |
|----------|-------|----------------|
| `use_in_lora_merge`, `use_in_compat_fix` | LoRA rows or a pair to Merge LoRA / Fix conflict | `MainWindow` (asks before a replace) |
| `check_in_compat` | rows to measure on Compatibility | `MainWindow` |
| `use_in_merge` | an image of an exploration to Merge | `MainWindow` |
| `try_in_preview`, `loras_in_preview`, `picture_in_preview` | a temporary merge, two LoRAs or a picture's settings to Preview | `MainWindow` |
| `send_from_library`, `load_from_history` | a LoRA of the Library, a History entry to its page | `MainWindow` |
| `change_images_folder`, `change_library_folders` | open Settings at one field | `MainWindow` |
| `show_page` | show a page by key | `MainWindow` |

Each callback returns `""` when it did something, otherwise the reason why nothing changed.

## Simple and Advanced mode, help and explanations

| Module | Purpose |
|--------|---------|
| `viewmodel/modes.py` | `UiMode`, `FieldModes`: which field is advanced (`<page>.<row>` keys); a field nobody registered is visible |
| `ui/widgets/mode_switch.py` | `ModeController`: applies the mode to the registered widgets |
| `ui/widgets/help_card.py` | `HelpButton` (the ? next to a field), `HelpCardDialog` (the card, from `guide/`) |
| `ui/widgets/help_follow.py` | `follow_command`: the ? of a form shared by commands opens the card of the command shown |
| `ui/widgets/command_view.py` | `CommandView`: the equivalent command line, copyable |
| `ui/manual_keys.py` | `page_help_keys`: the card keys of the ? buttons of every page, in order (for the user manual, `tools/manual.py`) |

## Shared widgets (`ui/widgets/`)

| Group | Modules and main classes |
|-------|--------------------------|
| Inputs | `path_picker.py` (`PathPicker`), `model_picker.py` (`ModelPicker`), `choice_combo.py` (`ChoiceCombo`), `block_weights.py` (`BlockWeightsWidget`), `saved_presets.py` (`SavedPresetsBar`, the presets of the user in that editor), `lora_list.py` (`LoraList`, `LoraRow`, `WeightsDialog`, `LoraListSettings`), `file_list.py` (`FileList`), `recent_files.py` (`RecentButton` of the model fields, `RecentFilesBox` in Settings; menu from `viewmodel/recent_menu.py`), `save_bar.py` (`SaveBar`), `preview_mode_bar.py` (`PreviewModeBar`) |
| Feedback | `problem_list.py` (`ProblemList`, what to fix), `finding_list.py` (`FindingList`, warnings and errors of a job), `run_status.py` (`RunStatus`, why the run buttons are off), `log_view.py` (`LogView`), `job_progress.py` (`JobProgress`, one job with Cancel) |
| Folders | `images_folder.py` (`ImagesFolderBar` in Preview, `ImagesFolderBox` in Settings), `library_folders.py` (`LibraryFoldersBox`), `output_folders.py` (`OutputFoldersBox`, where Browse of an output opens) |
| Results | `heatmap_view.py` (`HeatmapView`), `image_view.py` (`ImageView`), `thumbnail.py`, `civitai_sites.py` (`CivitaiSitesBox`), `civitai_images.py` (`CivitaiImagesBox`: images on/off, level limit, adult levels behind a confirmed warning) |
| Style | `styles.py` (shared style strings) |
| Window | `page_buttons.py` (`PageButtons`, the sidebar: a button per page, group titles, arrow keys, scrolls in a short window) |
| Layout | `fitting_scroll.py` (`fitting_scroll_area`: scrolls up and down only below the minimum size of its widget; the Library detail) |

## Viewmodel (`viewmodel/`, no Qt)

| Role | Modules |
|------|---------|
| Form: fields as frozen data, parsing, the arguments of the command | `<op>_form.py`: `MergeForm`, `PreviewForm`, `BakeForm`, `CompatForm`, `AnalysisForm`, ...; `merge_args`, `merge_job`, `bake_args`, `generate_args`, `grid_args`, `explore_args`, `blocks_args`, `convert_args`, `compat_fix_args`, `lora_extract_args` |
| Validation | `form_checks.py` (`FormProblem`; `file_problems`, `output_problems`, `precision_problems`, shared by all forms), `<op>_validation.py` (`validate_form`) |
| Results | `<op>_result.py` and `<op>_run.py`: the words of a finished check or run, the files written, the JSON and CSV savers |
| Recipes | `merge_recipe.py` (`load_recipe`, `apply_recipe`, `hash_warning`), `*_recipe.py` for the other operations |
| Hidden options | `<op>_hidden.py`, `hidden_note.py`: the note for options a form keeps but does not show |
| Hand-overs | `preview_handoff.py` (`LoraHandoff`, `pair_handoff`, `lost_loras`), `preview_merge.py` (`TemporaryMerge`), `library_handoff.py` (`SendTarget`), `library_epochs_handoff.py` (`epochs_to_compare`, `compare_refusal`), `compat_fix_handoff.py` (`FixPair`) |
| Shared small pieces | `run_status.py` (`run_status_text`), `job_reason.py` (`job_reason`), `finding_rows.py` (`FindingRow`, `rows_of_job`), `progress_box.py` (`ProgressBox`), `path_text.py` (`expand_home`, `browse_start`), `weights_edit.py` (`WeightsEdit`), `lora_choices.py`, `model_summary.py` (`ModelSummary`, `FileFacts`, `check_model_path`), `merge_choices.py`, `merge_bounds.py`, `listing.py` (`or_list`), `images_folder.py` (`FolderUsage`, `folder_usage`) |
| Library, History and Runtime state | `library_state.py` (`LibraryState`, `read_library`), `history_state.py` (`HistoryState`, `read_history`), `history_table.py` (`HistoryRow`), `runtime_state.py` (`RuntimeReport`, `read_runtime`), `runtime_models.py` (`ModelEntry`, `model_entries`) |

## Jobs and events (shared by every page)

| Module | Purpose | Main names |
|--------|---------|------------|
| `jobs/spec.py` | a job: label for the user and the argument tuple of one command; never a shell string | `JobSpec`, `job_args`, `job_command`, `equivalent_command`, `copyable_command` |
| `jobs/runner.py` | runs one `--events` child; reads stdout (events) and stderr (raw lines); SIGINT, then SIGTERM, then SIGKILL on cancel | `run_job`, `run_command`, `JobResult`, `JobOutcome` |
| `jobs/drive.py` | runs the next waiting job of a queue to its end | `run_next` |
| `jobs/queue.py` | which job ran, runs, waits; locked (cancel from another thread) | `JobQueue`, `JobSnapshot`, `JobStatus` |
| `jobs/events.py` | the child's events as typed values | `LineEvent`, `ProgressEvent`, `FindingEvent`, `ErrorEvent`, `ExitEvent`, `parse_stdout_line` |
| `jobs/coalesce.py` | batches events for the window | `EventCoalescer`, `EventBatch` |
| `jobs/display.py` | words and numbers of a job (status, progress, size) | `status_text`, `progress_text`, `human_size` |
| `jobs/selection.py` | which job the Queue selects when its list changes | `job_to_select` |
| `cli_events.py` (`src/`) | the child side of `--events`: one JSON object per line | `run_with_events`, `wants_events` |

Event types on stdout: `line` (what the command prints), `progress` (about ten a second at most),
`finding` (a warning or an error of a check, once per code and message), `error` (the error the command
stopped with, with its guide group), `exit` (always last).

## Queue and Settings

- **Queue** (`queue_page.py`): the jobs with state and progress, the log of the selected one, and
  Cancel, Remove finished and Copy command. It only shows what `JobWorker` reports.
- **Settings** (`settings_page.py`): folders (data, Images, new models, LoRA Library), graphics card, language,
  Civitai on or off. It edits settings through `runtime/settings_edit.py` and saves them with
  `runtime/settings.py`.
- Closing the window with jobs running asks first; `JobWorker.shutdown` cancels every job and waits,
  so no child is left behind.

## Tests

- `tests/e2e/` drives the real `MainWindow` with pytest-qt, offscreen: 852 tests in 51 files (every
  page, both languages and modes, hand-overs, Queue, Library, History, Runtime window). Fixtures and
  helpers: see [tests.md](tests.md).
- `tests/unit/test_viewmodel_*.py` (91 files) and `test_guide_*`, `test_i18n_*` cover the Qt-free part.

## Related areas

- [app.md](app.md): `guide/`, `i18n/`, `jobs/`, `library/`, `history/`, `preview/`, `heatmap/`,
  `runtime/`, `bootstrap/`, `runtime_scripts/`.
- [cli.md](cli.md): the `gui` command and the `--events` mode that the jobs call.
- [tests.md](tests.md): the e2e suite and its fakes.
- [INDEX.md](INDEX.md): overview.
