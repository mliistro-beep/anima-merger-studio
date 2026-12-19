Last updated: 2026-12-12

# CLI codemap - `anima-merger`

**Entry points:** `anima_merger.cli:main` (console script `anima-merger`, `pyproject.toml`);
`__main__.py` (`python -m anima_merger`) calls the same `main`.
**Window:** `gui` (and `anima-merger` alone, when `display.py` finds a display) runs `main.run_gui`, which imports
PySide6 only then. **`--events`** (global option, before the command, `cli_events.py`) writes one JSON object per
line on stdout; the window's jobs run every command that way (see [gui.md](gui.md), [app.md](app.md)).
**Modules:** `cli.py`, `cli_parsers.py`, `cli_help.py`, `cli_run.py`, `cli_op_format.py`, `cli_format.py`,
`cli_blockmap.py`, `cli_blockmap_format.py`, `cli_merge.py`, `cli_merge_usage.py`, `cli_merge_format.py`, `cli_bake.py`, `cli_bake_format.py`, `cli_bake_help.py`, `cli_lora_groups.py`,
`cli_lora_merge.py`, `cli_lora_merge_parser.py`, `cli_lora_merge_format.py`, `cli_lora_merge_help.py`, `cli_rank_options.py`,
`cli_lora_resize.py`, `cli_lora_resize_parser.py`, `cli_lora_resize_format.py`, `cli_lora_resize_help.py`, `cli_op_report.py`,
`cli_extract.py`, `cli_extract_parser.py`, `cli_extract_format.py`, `cli_extract_help.py`, `cli_lora_entries.py`,
`cli_compat.py`, `cli_compat_format.py`, `cli_compat_blocks.py`, `cli_compat_sum.py`, `cli_compat_advice.py`, `cli_compat_table.py`, `cli_compat_csv.py`, `cli_compat_help.py`,
`cli_compat_fix.py`, `cli_compat_fix_parser.py`, `cli_compat_fix_format.py`, `cli_compat_fix_table.py`, `cli_compat_fix_help.py`, `cli_ready_command.py`,
`cli_compat_epochs.py`, `cli_compat_epochs_args.py`, `cli_compat_epochs_format.py`, `cli_compat_epochs_table.py`, `cli_compat_epochs_blocks.py`, `cli_compat_epochs_advice.py`, `cli_compat_epochs_csv.py`, `cli_compat_epochs_help.py`,
`cli_convert.py`, `cli_remap.py`, `cli_recipe.py`, `cli_recipe_format.py`, `cli_recipe_lora_fix.py`, `cli_analyze.py`, `cli_analyze_format.py`, `cli_analyze_lora.py`, `cli_analyze_lora_format.py`, `cli_analyze_lora_weights.py`, `cli_analyze_lora_declared.py`,
`cli_compare.py`, `cli_compare_format.py`, `cli_help_analysis.py`,
`cli_generate.py`, `cli_generate_parser.py`, `cli_generate_help.py`, `cli_generate_plan.py`, `cli_generate_loras.py`,
`cli_generate_models.py`, `cli_generate_output.py`, `cli_generate_context.py`, `cli_generate_format.py`,
`cli_generate_hashes.py`, `cli_generate_report.py`, `cli_generate_errors.py` (M3.5b),
`cli_generate_merge.py`, `cli_generate_merge_text.py`, `cli_merge_options.py` (M3.6),
`cli_grid.py`, `cli_grid_parser.py`, `cli_grid_help.py`, `cli_grid_plan.py`, `cli_grid_format.py`,
`cli_grid_report.py` (M3.7a), `cli_grid_sheet.py`, `cli_grid_queue.py` (M3.7b),
`cli_blocks.py`, `cli_blocks_parser.py`, `cli_blocks_plan.py`, `cli_blocks_format.py`, `cli_blocks_help.py` (M3.8a), `cli_grid_scale.py` (M3.8c),
`cli_explore.py`, `cli_explore_parser.py`, `cli_explore_plan.py`, `cli_explore_format.py`, `cli_explore_help.py` (M3.9).

`generate` (M3.5b): the parser and the help import only argparse and `cli_lora_groups` (`GENERATE_TEXTS`,
`strength_only=True`, at most 16 LoRAs), so `--help` never loads pydantic or torch. The run builds a plan
(checkpoint blocks from the header, each LoRA checked against them with a ready `remap` line when it has
fewer blocks, text encoder and VAE from the linked models, destination, memory profile from
`preview/memory_plan.py`), then hashes the files unless `--no-hash`, then starts
`runtime_scripts/generate.py` in the runtime venv through `preview/run_process.py`. `--check` stops after the
plan. With `--merge` (M3.6, exclusive with `--model`) the merge options are those of `merge`
(`cli_merge_options.py`, shared; a `--weights` after a `--lora` is a usage error), `check_merge` runs
before the start and the merge job file is written for the script. `cli_generate_output.py` removes only a `.partial` this run created (`PARTIAL: created`) and never one
the script reported as `KEPT:`. Exit codes: 0, 1, 2, 130, 141.

`grid` (M3.7a): the `generate` base options (shared through `cli_generate_parser.with_out` and
`check_base_args`) plus `--x/--y/--z NAME=v1,v2,...` and `--out DIR`; the parser and the help never load
torch or pydantic. Values are checked per cell through `generation_request` (exit 2). The plan prints the
axes, the cells, the loads and the time estimate; `--check` stops there. The run writes the job file, then
`grid.json`, then starts `runtime_scripts/generate_grid.py`; the same definition with `--out` resumes,
skipping written cells. Exit codes: 0, 1 (some cells not made, with how to resume), 2, 130 (written cells
stay), 141.
M3.7b: a complete folder rebuilds only the sheet (sheet-only runtime run, no model). `--queue FILE...`
(only with `--check` and `--no-hash`) parses and plans every line before starting (an error names file and
line, exit 2 for a bad file or line, 1 for a plan problem), runs the grids one at a time, skips complete
ones, prints a done/incomplete/failed summary (also on Ctrl+C, exit 130) and exits 1 if a grid is not
complete. `grid.lock` refuses a second run on the same folder. One output line per cell.
M3.8a: `--check` with an `--out` that cannot be made prints the problem and exits 1 (no lock is read; it used to crash).

`blocks` (M3.8a, Effective Block Analyzer, cells part): the `generate` options (no `--merge`) plus `--value V` (default 0, between -10 and 10), `--groups N` (default 4) or `--blocks LIST`
(`0-10,18-27`), and `--out DIR`. The first `--lora` is the one analysed; a second one stays in every cell. Cells:
reference, one per group of the blocks the LoRA has weights in (scaled to `--value`), LoRA off; at most 100 cells.
Plan, folder (`blocks_MODEL_DATE-TIME`), lock, resume, sheet and exit codes are those of `grid`, through
`cli_grid.run_planned`, which `blocks` shares with `grid`. The first lines say which LoRA, its blocks and the value.
The block scale is applied by the script while the LoRA is read. Parser and help import no torch or pydantic.
M3.8b: after the sheets, `blocks` scores each cell against the reference and prints the
ranking of the groups (`cli_blocks_format.blocks_result_lines`): share of the effect, mean difference,
changed pixels, and a reading note. It says why there is no ranking when the LoRA off barely differs
from the reference (`OFF_MIN_MEAN_DIFF`) or a score is missing. The folder gets `diff_NN.png` for each
cell but the reference, and `blocks.csv`. The `DIFF`, `CSV` and `SCORE` lines are parsed in
`preview/run_process.py`; `cli_grid_report.py` keeps at most `MAX_CELLS` scores. A complete folder is
rebuilt without models (sheet-only run), and that run rewrites the same files.

M3.8c: `grid` takes the axis `scale=V1,V2,...` (values -10 to 10) with `--scale-blocks LIST` (one
selection, not one cell per item; ranges and overlaps allowed, at most 256 items, blocks below 256) and
`--scale-lora N` (default 1, counting from the first `--lora`). The options are read only with the axis
(usage error, exit 2, otherwise); the axis needs `--lora` and `--scale-blocks`, and a model axis is refused.
The plan stops before any start when the LoRA has no weights in the selected blocks, a block is past the end
of the model, the scaled LoRA has strength 0, or it is given twice. Value 1 gives no block scale. Labels
`blocks 12-15 x0.5` (`LoRA N` in front with several `--lora`) replace the axis values, so `grid.json`, the
sheet and resume hold them; `grid.json` gets `scale_lora` (number and file name) only with a scale axis. Works
with `--merge` and the merge axes. Numeric axes (seed, steps, cfg, flow_shift, strength, weight, scale) now refuse
non-ASCII digits, spaces around the value and `_`. `cli_grid_scale.py` (`again_problems`, shared with `blocks`;
`has_scale_axis`; `scale_target`; `zero_strength_problems`) uses `preview/scale_axis.py` (`scale_blocks_of`,
`scale_label`, `relabel_scale`).

M3.9: `explore --merge A B [C ...] --prompt TEXT [--method M] [--low X] [--high X] [--count N]
[--explore-seed S] [--out DIR]` plus the `generate` options without `--model`, `--weights`, `--preset` and
`--random-seed` (refused, exit 2, with what to do instead). At least two checkpoints; `--count` 1 to
`MAX_CELLS` (default 8); `--low` above `--high` is a usage error. The weight seeds come from
`random.Random(explore seed)` (`preview/explore_seeds.py`); a run without `--explore-seed` takes a fresh
one from `secrets` and prints it, to repeat the run. `make_explore_plan` gives `make_grid_plan` a one-axis
layout (`explore_cells`, label `wseed N`), the prefix `explore_` and `explore_seed`; the run is
`cli_grid.run_planned` with `explore_lines` as the intro. After the sheet, also on a rebuild,
`explore_result_lines` prints the title, then per cell a comment and the `anima-merger merge` line with
absolute, shell-quoted paths: `--precision bf16 --random-seed N --low X --high X --out
<folder>/explore_wseed_N.safetensors` (`ready_merge_command(use, out=)`). It writes `explore.txt`
(`preview/explore_files.py`, `.partial` then published); a write error is said and the lines are still
shown. `resume_text` names `--explore-seed` and `--count`; `grid_description` puts `explore.seed` in
`grid.json` only for an explore run. `add_generate_options` gained `with_model` and `with_weights`. Parser
and help import no torch or pydantic. `ordered_bounds` (`core/weights_presets.py`) is public.

The command line is the only frontend today. It parses arguments, calls the operations in
`core/`, prints the text built by the `*_format` modules, and returns an exit code. Only `cli.py`
and `cli_blockmap.py` print; the format modules return plain strings.

```
anima-merger
├── inspect PATH... [--csv FILE] [--overwrite] [--no-recursive] [--summary-only]
└── blockmap PATH... [--labels FILE] [--out DIR] [--hash] [--no-recursive]
```

Usage errors (argparse): `--overwrite` without `--csv`; `--hash` without `--out`. Running with no
command prints the help and exits 2. `--version` prints `anima-merger 0.1.0`. Help texts with
exit codes are in `cli.py` (`_EXIT_CODES_HELP`, `_BLOCKMAP_EXIT_CODES_HELP`) and in the
descriptions `_INSPECT_DESCRIPTION` and `_BLOCKMAP_DESCRIPTION`.

## Modules

| Module | Role | Imports from the package |
|--------|------|--------------------------|
| `cli_parsers.py`, `cli_help.py` | Parsers of `merge`, `bake`, `lora-merge`, `lora-resize`, `extract`, `convert`, `remap`, `recipe`, `SafeArgumentParser` (escapes errors, no abbreviations), help texts built from `METHODS` and `PRESETS`; torch-free | `core.methods_registry`, `core.weights_presets` |
| `cli_run.py`, `cli_op_format.py` | Shared run guard (exit codes, plain OSError text), progress in bytes, free space of a folder (`free_space`), the reliability labels and `finding_text` shared by all commands, warning lines, written lines with a label, the space line (`space_line`, "at most" when the size is an upper bound), CSV numbers with 6 significant digits (`csv_number`) | `core` errors |
| `cli_op_report.py` | Shared by `lora-merge`, `lora-resize` and `extract` (not `bake`, whose space check covers two folders): `report_findings` (warnings to stdout, errors to stderr, skipping those already shown), `check_disk_space` (the "not enough free disk space" error), `write_table` (the CSV after the LoRA; a failure keeps the LoRA and gives the command's advice) and the general `write_report_file` under it, used by `compat-fix` for its JSON | `cli_run`, `cli_op_format`, `core.analyze_export` |
| `cli_analyze.py`, `cli_analyze_format.py`, `cli_analyze_lora.py`, `cli_analyze_lora_format.py`, `cli_analyze_lora_weights.py`, `cli_analyze_lora_declared.py` | `analyze`: dispatch on `classify_header` (checkpoint: unchanged path and output; LoRA or variant: `analyze_lora`; else "not an Anima checkpoint or LoRA"), `--source-blocks` for LoRAs only (refused for a checkpoint, also one of an unsupported generation); LoRA text: file, modules, findings, weights with a terminal heatmap (one `#` bar per block scaled to the strongest), effective rank, zero/negligible modules, training settings, tags, trigger candidates, recipe; JSON `kind: lora` (no absolute path in it), CSV per module | `core.analyze`, `core.lora_analysis`, `core.lora_analysis_export`, `core.analyze_export`, `cli_op_format` |
| `cli_compat.py`, `cli_compat_format.py`, `cli_compat_blocks.py`, `cli_compat_sum.py`, `cli_compat_advice.py`, `cli_compat_table.py`, `cli_compat_csv.py`, `cli_compat_help.py` | `compat`: 2-8 `--lora` groups (`COMPAT_TEXTS`, minimum 2), `--base`, `--all-pairs`; text: overall light and reasons (LoRAs named with their position), one line per LoRA, pairs table, block map of the worst pair (worst light, then severity normalized by the red thresholds; signed bars, G/Y/R, '.' small share, '?' not measured), sum of 3+ LoRAs with scaled limits, base line (touched tensors only, no light), suggestions with a ready-to-use fragment on its own line (`--strength`, `--weights` with "written for N blocks" when remapped; for `fix_conflict` a whole `anima-merger compat-fix --keep X --fix Y --out NEW.safetensors` line with the `--source-blocks` the groups declared, built by `cli_ready_command.ready_path`: shell-quoted, `./` before a leading dash, and a note instead of the line when a name has characters `safe_text` would change), findings, reminder; JSON `kind: compat` (file names only, `base` null only when not given); CSV per pair and scope with indexes, strengths and the pair light read from the report | `core.compat`, `core.compat_export`, `cli_lora_groups`, `cli_lora_entries`, `cli_op_format` |
| `cli_compat_fix.py`, `cli_compat_fix_parser.py`, `cli_compat_fix_format.py`, `cli_compat_fix_table.py`, `cli_compat_fix_help.py`, `cli_ready_command.py` | `compat-fix --keep A --fix B --out FILE`: `--side`, `--amount`, `--directions`, `--blocks` (comma list with inclusive ranges, checked against the largest generation at parse time and against the LoRAs by the core), `--precision`, `--metadata`, `--no-hash`, `--keep-source-blocks`, `--fix-source-blocks`, `--check`, `--json`. A real run is one pass: JSON destination, headers, what was understood, exact disk space from `estimate_compat_fix_bytes` (headers only), `run_compat_fix`, report, JSON; `check_compat_fix` runs only with `--check`. Text: before -> after table (cosine, overlap above chance, share that remains; `+0.000` never `-0.000`) in total, per block and per component, module counts, findings, reliability note, ready-to-use `compat` line to measure again. Exit 0 written or check passed, 1 typed error (also when only the JSON failed: the LoRA stays), 2 usage, 130 Ctrl+C (after the LoRA is complete the message says where it is and whether the JSON exists). The parser module copies `SIDES` and `ALL_DIRECTIONS` (a test keeps them equal to the core) so building the parsers loads neither torch nor pydantic | `core.compat_fix`, `core.compat_fix_export`, `cli_op_report`, `cli_op_format`, `cli_run` |
| `cli_compat_epochs.py`, `cli_compat_epochs_args.py`, `cli_compat_epochs_format.py`, `cli_compat_epochs_table.py`, `cli_compat_epochs_blocks.py`, `cli_compat_epochs_advice.py`, `cli_compat_epochs_csv.py`, `cli_compat_epochs_help.py` | `compat --epochs`: one folder or 2-30 files, an alternative to `--lora` (`cli_compat.py` dispatches); `--strength`, `--weights`, `--source-blocks` given once for all the epochs (stored by `cli_lora_groups` in a frozen `EpochOptions`), `--base`; refused with exit code 2: `--lora` or `--all-pairs` together with it, a folder mixed with files, two folders, one file, more than 30, a path that does not exist, an option twice; exit code 1 when strength 0 or the weights zero every module; text: header (training, order criterion, growth unit), legend label -> quoted file name, epochs table (cosines to 4 decimals, `>0.9999` below 1), one line per block (bar of the final norm, share first -> last, ratio, `*` on blocks named by a signal), components, signals, candidates with the ready `--strength` fragment (numbers only; says when it holds only with the given `--weights`), advice, findings, modules not measured, reminder; JSON `kind: compat_epochs` (file names only, thresholds and limits used); CSV per epoch and scope (total, block, component); help section with thresholds read from the code | `core.compat_epochs`, `core.compat_epochs_files`, `core.compat_epochs_export`, `cli_lora_groups`, `cli_lora_entries`, `cli_compat_advice`, `cli_run` |
| `cli_lora_entries.py` | Reading of the `--lora` groups into merge entries with block weights parsed for the target generation (a weightless prepare first), shared by `lora-merge` and `compat`; `LoraInputError` (`bake` uses it too) | `core.lora_merge_prepare`, `core.weights_text` |
| `cli_merge.py`, `cli_merge_usage.py`, `cli_merge_format.py` | `merge`: usage rules, what was understood, findings, result, `--check` | `core.merge_ckpt`, `core.weights_text` |
| `cli_bake.py`, `cli_bake_format.py`, `cli_bake_help.py` | `bake`: per-LoRA option groups from `cli_lora_groups`, what was understood, findings, disk space (result plus text encoder files, checked before hashing), TE plan and files written before the bake and removed by identity if the checkpoint was not published, summary with rounding loss; errors name the LoRA ("LoRA N (name)") | `core.lora_apply`, `core.lora_te_plan`, `core.lora_te_split` (lazy), `core.weights_text`, `cli_lora_groups` |
| `cli_lora_groups.py` | The `--lora` groups of `bake` and `lora-merge`: argparse actions (`--strength`, `--weights`, `--source-blocks` apply to the last `--lora`; frozen `LoraGroup`), finite-number check, and the texts that differ per command (`LoraCommandTexts`: limit, `--lora` help, "too many" advice; `BAKE_TEXTS`, `MERGE_TEXTS`); torch-free | `core.source_limits` |
| `cli_lora_merge.py`, `cli_lora_merge_parser.py`, `cli_lora_merge_format.py`, `cli_lora_merge_help.py` | `lora-merge`: same `--lora` groups as `bake` (up to 26); `--mode`/`--rank` rules (exit 2); a first `prepare_merge` without weights finds the target generation, then the weights are parsed for it (the note "the merge ends in N blocks because of LoRA X" only when the text would fit that LoRA's own generation); what was understood (printed before core errors), findings, disk space on the whole file size, progress, result with module counts, ranks, LoRA modules left out, energy total and the 5 weakest modules in svd; with `--rank-method`/`--rank-param` (svd only, `--rank` is the maximum) the ranks min/median/max | `core.lora_merge`, `core.lora_merge_prepare`, `core.weights_text`, `cli_lora_groups`, `cli_rank_options` |
| `cli_rank_options.py` | `--rank-method` and `--rank-param` shared by `lora-merge` and `lora-resize`: ranges per method checked at parse time (exit 2), `rank_value`, `finite_param`, `rank_rule_for` (core imported lazily); torch-free | `core.lora_format` |
| `cli_extract.py`, `cli_extract_parser.py`, `cli_extract_format.py`, `cli_extract_help.py` | `extract`: `--base` and `--tuned` named on purpose (swapped they give the opposite LoRA; the echo says the direction); `--rank` 32 by default and the maximum of a dynamic rule (the echo says so when it was not given); only fixed, sv_ratio, sv_fro (sv_cumulative and sv_knee refused at parse time with the advice to extract high and lora-resize); `--include adaln,llm_adapter`; `--check` reads headers only and `--csv` with it is a usage error; result with modules, ranks, size, energy, 5 weakest modules, 5 most and least changed blocks; CSV per module (module, group, block, rank, energy_kept, relative_change) | `core.lora_extract`, `cli_rank_options`, `cli_op_report` |
| `cli_lora_resize.py`, `cli_lora_resize_parser.py`, `cli_lora_resize_format.py`, `cli_lora_resize_help.py` | `lora-resize`: usage rules (fixed needs `--rank`, a dynamic method `--rank-param`; without `--rank` the maximum is the largest module rank of the file); CSV destination checked first; a header-only check first (errors stop before any factor is read), space on the largest possible size; `--check` scans and with `--csv` writes the table; result with ranks before and after, sizes, energy and the 5 weakest modules; CSV written after the LoRA (a failure keeps the LoRA and says so); `energy_kept` rounded to 6 digits | `core.lora_resize`, `core.lora_merge_prepare`, `core.analyze_export`, `core.escape`, `cli_rank_options` |
| `cli_convert.py`, `cli_remap.py` | `convert`, `remap`: thin calls to the core | `core.precision`, `core.lora_format.convert`, `core.remap_*` |
| `cli_recipe.py`, `cli_recipe_format.py`, `cli_recipe_lora_merge.py`, `cli_recipe_lora_extract.py`, `cli_recipe_lora_fix.py` | `recipe`: reads the header only, no torch; prints schema 1 (merge), 2 (bake), 3 (LoRA merge or resize: LoRAs, mode, rank or rule, energy kept, metadata option, format, precision) and 4 (LoRA extraction: base, tuned, modules, rule, energy or "not recorded for a fixed rank", SVD parameters) and 5 (LoRA conflict fix: reference and fixed LoRA with hashes, method, side, amount, directions, blocks, metadata option, precision) | `core.recipe`, `core.recipe_lora_merge`, `core.recipe_lora_extract`, `core.recipe_lora_fix` |
| `cli_history.py`, `cli_history_parser.py`, `cli_history_format.py`, `cli_history_help.py` | `history [list [--limit N] [--outcome O] [--command C] [--search TEXT] \| search TEXT \| show ID]` (M4.9a): reads `history.jsonl` only (never creates it); list newest first (default 20, 0 all) with short id, local time, outcome, command, duration, first file written or error; `show` by id or a unique start of at least 4 hex digits; damaged and newer lines are counted on stderr. `cli_history_help.RECORDED_COMMANDS` (no imports) is the list of the recorded commands | `history.journal`, `history.search`, `cli_history_record`, `jobs.spec` |
| `cli_history_record.py` | `run_recorded(args, argv, runner)`: runs a recorded command inside `core.run_notes.collecting()` and appends one History entry however it ends (0 finished, 130 cancelled, else failed; an exception that escapes is recorded, then goes on; `sys.exit` with its code); the working folder is read when the run starts; `journal_path()` (data folder from the variable, else the settings, else the default; makes nothing, recording makes it private 0700); `command_tokens` (the whole line when it does not start with global options and the command). Any failure while recording (even an unexpected one) is a warning, never a change of the exit code nor of the error of the command; a failed rewrite after the entry was appended has its own warning. Imported lazily by `cli._main` (pydantic) | `history.*`, `core.run_notes`, `runtime.data_dir`, `runtime.settings`, `cli_run` |
| `cli_license.py`, `cli_license_parser.py` | `license [--full]` (M5r8a): version, author, GPL notice without warranty, the notice Before you start in the language of the explanations (settings, else LC_ALL / LC_MESSAGES / LANG) and the credits; `--full` adds the GPL text. Asks and saves nothing; not a job (`jobs.spec` leaves it out, like `gui`). The parser lives apart because `cli_license` imports `cli` | `about.notice`, `runtime.language`, `runtime.data_dir` |
| `cli.py` | Parser (argparse, six sub-parsers, lazy dispatch), `main`, the `inspect` run, progress and error printing shared with `cli_blockmap` | `cli_format`, `core.errors`, `core.inspect` (top); `cli_blockmap` (lazy, inside `main`); `core.jobs` (type) |
| `cli_format.py` | Text of `inspect`: lines per file, warnings, summary, the "left out" note. Plain strings | `core.arch` (`find_variant`, `lora_generation`), `core.inspect`, `core.inspect.kinds`, `core.inspect.scan` |
| `cli_blockmap.py` | `run_blockmap(args)`: labels, destinations, scan and maps, hashes, groups, summary, the four output files | `cli` (exit codes, progress, `print_error`), `cli_blockmap_format`, `cli_format`, `core.blockmap` (torch), `core.safe_write`, `core.messages`, `core.jobs` |
| `cli_blockmap_format.py` | Text of `blockmap`: group table, summary, skipped/labels notes, "Tables written to" line | `cli_format`, `core.arch` (`Component`); `core.blockmap` only under `TYPE_CHECKING` |
| `cli_blocks.py`, `cli_blocks_parser.py`, `cli_blocks_plan.py`, `cli_blocks_format.py`, `cli_blocks_help.py` | `blocks`: `run_blocks` calls `cli_grid.run_planned` with `make_blocks_plan` (grid plan with the `blocks` layout and prefix); parser checks `--value` range, `--groups`/`--blocks` exclusion (exit 2), LoRA needed; format prints the analysed LoRA line and its blocks, then the written files and the ranking; `again_problems` comes from `cli_grid_scale` (M3.8c) | `cli_generate_parser`, `cli_generate_plan`, `cli_grid`, `cli_grid_plan`, `cli_grid_format`, `cli_grid_scale`, `cli_run`, `cli_format`, `preview.block_ranges`, `preview.blocks_cells`, `preview.blocks_scores`, `preview.grid_axes` |
| `cli_grid_scale.py` | `grid` scale axis (M3.8c): `again_problems` (the LoRA given twice, shared with `blocks`), `has_scale_axis`, `scale_target` (LoRA, blocks it really has weights in, problems), `zero_strength_problems` (strength 0 on the scaled LoRA) | `cli_format`, `cli_generate_plan`, `preview.block_ranges`, `preview.grid_axes`, `preview.grid_cells`, `preview.scale_axis` |
| `cli_explore.py`, `cli_explore_parser.py`, `cli_explore_plan.py`, `cli_explore_format.py`, `cli_explore_help.py` | `explore` (M3.9): `run_explore` calls `cli_grid.run_planned` through `cli_run.guarded`; the parser refuses fixed weights, fewer than two models, bounds and a seed out of range (exit 2) and draws the weight seeds; the plan is the grid plan with the explore cells; the format prints the explore lines and the ready merge lines and writes `explore.txt`; help text with the exit codes | `cli_grid`, `cli_grid_plan`, `cli_grid_format`, `cli_grid_sheet`, `cli_generate_parser`, `cli_generate_merge_text`, `cli_merge_options`, `cli_run`, `cli_ready_command`, `preview.explore_seeds`, `preview.explore_cells`, `preview.explore_files`, `core.methods_registry`, `core.source_limits`, `core.weights_presets` (`ordered_bounds`) |

Public functions:

- `cli.py`: `main(argv=None) -> int`, `progress_for(stream, phase)`, `clear_progress(stream)`,
  `print_error(text)`.
- `cli_format.py`: `safe_text`, `format_size`, `describe(report)`, `warning_lines(report)`,
  `report_lines(reports)`, `format_summary(result, csv_path)`, `left_out_lines(...)`.
- `cli_blockmap.py`: `run_blockmap(args)`; constants `FILES_NAME`, `GROUPS_NAME`, `SKIPPED_NAME`,
  `INFO_NAME`, `OUTPUT_NAMES` (write order).
- `cli_blockmap_format.py`: `top_blocks(group, count=3)`, `group_table_lines(report)`,
  `tables_written_line(out_dir)`, `summary_lines(result, report, usage)`.

Modules of later commands and helpers without a table row here: `cli_library*.py` (`library`),
`cli_models*.py` (`models`), `cli_setup*.py` (`setup`), `cli_heatmap*.py` (`--heatmap`), `cli_recipe_bake.py`,
`cli_events.py` (`--events`), `display.py` (can a window open). The packages they call are in [app.md](app.md).

## Lazy imports and why

`cli.py` imports `anima_merger.cli_blockmap` inside `main()`, only when the `blockmap` command is
used. The same goes for `explore` (`_LAZY_COMMANDS`, with `grid` and `blocks`). Reason (stated in the module docstring): `cli_blockmap` pulls in `core.blockmap`, which
imports torch, numpy and pydantic and takes seconds to load; `inspect` and `--help` must stay fast.

Measured at runtime (this session, bytecode writing disabled):

- `import anima_merger.cli`: torch, numpy and pydantic are not loaded.
- `import anima_merger.cli_blockmap`: torch, numpy and pydantic are loaded.

`cli_blockmap_format.py` imports the block map types only under `TYPE_CHECKING`, so its tests
and its text building do not load torch. It needs `core.arch`, which is pure Python.

## Flow of each command

`inspect` (`cli._inspect`):
1. If `--csv`: `check_csv_destination` before the scan (fails early, creates nothing).
2. `inspect_paths` with a progress callback on stderr (only when stderr is a terminal).
3. If `--csv`: `write_csv` (no overwrite unless `--overwrite`).
4. Print the per-file lines (unless `--summary-only`), then the summary.

`blockmap` (`cli_blockmap.run_blockmap`), in this order:
1. Read `--labels` (if given).
2. Check `--out` (the folder must exist, must not be created; existing outputs are refused).
3. `block_map_paths` and `hash_files` (with `--hash`, only with `--out`).
4. `group_maps`, then print the summary (before any write, so it is seen even if a write fails).
5. Write `files.csv`, `groups.csv`, `skipped.csv`, then `info.json` last. An `info.json` on disk
   means the set is complete.
6. Print `Tables written to ...`.

## Exit codes

| Code | Constant | `inspect` | `blockmap` |
|------|----------|-----------|------------|
| 0 | `EXIT_OK` | run completed; unusable files are results, not errors | run completed; unmapped files are listed in `skipped.csv`; 0 also when no LoRA could be mapped |
| 1 | `EXIT_BAD_INPUT` | a path, or the CSV destination, is not valid; CSV not written | a path, the labels file or `--out` is not valid; a file cannot be hashed; a write fails (the message lists files already written) |
| 2 | `EXIT_USAGE` | wrong command line (argparse, or no command) | wrong command line (e.g. `--hash` without `--out`) |
| 130 | `EXIT_CANCELLED` | Ctrl+C; no half-written CSV left | Ctrl+C or `Cancelled`; the message lists outputs already written |
| 141 | `EXIT_PIPE_CLOSED` | reader closed the pipe (128 + SIGPIPE); output discarded with `_discard_stdout` | the same, but the tables are written before the error is raised |

Other codes are not produced by the CLI. Any uncaught exception other than `AnimaMergerError`
(and, for `blockmap`, `KeyboardInterrupt` and `Cancelled`) is a traceback, not a code.

## Output and safety

- `safe_text` (`cli_format.py`) neutralizes control and format characters in every string that
  comes from outside (file names, messages) before it is printed.
- `main()` switches stdout and stderr to `errors="backslashreplace"` when they support it, so an
  unencodable file name is shown escaped instead of crashing.
- Progress goes to stderr and only on a terminal (`\r` line, cleared at the end).

## Surprises and deviations from the project rules

- The project rules once allowed `print()` only in `cli.py`. `cli_blockmap.py` also prints; the
  exception is written in `pyproject.toml` (`per-file-ignores` for `T20`), and the file comment
  says it is "the blockmap run".
- `cli.py` also holds helpers that `cli_blockmap.py` imports (`print_error`, `progress_for`,
  `clear_progress`, exit constants). The shared helpers therefore sit in the module that is
  imported first.
- `__main__.py` and the console script both call `cli.main`; `main` returns the code and
  `__main__` calls `sys.exit`.
- The console script points to `cli:main`. With no subcommand, `main` runs `gui` when `display.py` finds a
  display (`argv = ["gui"]`); `anima_merger.main` is imported only then, so PySide6 is never loaded otherwise.

## Related areas

- [core.md](core.md): the operations and the errors these modules print.
- [tests.md](tests.md): `tests/unit/test_cli*.py`, `tests/integration/test_cli_script.py`.
- [INDEX.md](INDEX.md): overview.
