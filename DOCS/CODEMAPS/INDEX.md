Last updated: 2026-12-12

# Codemap index - Anima Merger Studio

Package `anima-merger` 0.1.0.dev0, Python 3.12+ (developed on 3.14). Branch `feat/m4-gui`: M4 (GUI and
guide) closed on 2026-12-12. Source of truth: the code under `src/anima_merger/`.

## What the app is today

A desktop window (PySide6) and a command line, both over the same operations in `core/`.

- **Window:** `anima-merger gui`, or `anima-merger` alone when a display is available. A sidebar with 14
  pages, in this order: Merge, Bake LoRA, Merge LoRA, Resize LoRA, Extract LoRA, Analysis, Compatibility,
  Fix conflict, Preview, Convert and remap, LoRA Library, History, Queue, Settings. The Runtime and models
  window (the runtime and the two model files of the previews) is opened from Settings or Preview. Every field
  has a ? button that opens its card, Simple and Advanced modes, Italian or English (chosen at start). Long operations run as
  `anima-merger --events` child processes, one at a time, with their log and cancel.
- **Command line:** 22 commands plus `gui`. Each one is described in [cli.md](cli.md); the list:

| Command | What it does |
|---------|--------------|
| `inspect` | says what each model file is, from its header |
| `blockmap` | size of a LoRA's update per block and component |
| `merge` | checkpoint merge with a method and weights per block (`--check` only checks) |
| `bake` | LoRAs baked into a checkpoint |
| `lora-merge` | several LoRAs into one (`concat` or `svd`) |
| `lora-resize` | a LoRA to a smaller rank |
| `extract` | a LoRA from the difference of two checkpoints |
| `compat` | compatibility of 2-8 LoRAs, or of the epochs of one LoRA (`--epochs`) |
| `compat-fix` | a LoRA written again without what it has in common with another |
| `convert` | precision, LoRA format or checkpoint prefix |
| `remap` | a LoRA to a larger generation (28 to 40 or 52 blocks) |
| `recipe` | the recipe stored in a merged file |
| `analyze` | facts and integrity of a checkpoint, or the analysis of a LoRA |
| `compare` | distances between two checkpoints, per block |
| `setup` | install or check the runtime (venv, sd-scripts) in the data folder |
| `models` | link, unlink and verify the model files of the previews |
| `library` | the LoRA Library: `folders`, `scan`, `list`, `show`, `set`, `forget`, `import-labels`, `civitai`, `civitai-site` |
| `history` | the History journal: list, search, show |
| `generate` | one image with Anima (and LoRAs or a temporary merge) |
| `grid` | a grid of images over axes (values, blocks, scale, model, merge) |
| `blocks` | the Effective Block Analyzer: one LoRA, its blocks, scores and ranking |
| `explore` | the same image with random weights from a seed, for a merge |

Shared by all: the data folder (`ANIMA_MERGER_DATA_DIR`) and the explanation cards (`guide/`). The commands
that record a run also write the History journal. The runtime is installed on the first start by `launcher.py`.

## Codemaps

| File | Covers |
|------|--------|
| [core.md](core.md) | `src/anima_merger/core/`: packages, public API, dependencies, error hierarchy, data files |
| [cli.md](cli.md) | `cli.py` and the `cli_*.py` modules: commands, `--events`, lazy imports, exit codes |
| [gui.md](gui.md) | `ui/` and `viewmodel/`: the window, the 14 pages, the form to job flow, widgets, Qt-free forms |
| [app.md](app.md) | `guide/`, `i18n/`, `jobs/`, `library/`, `history/`, `preview/`, `heatmap/`, `runtime/`, `bootstrap/`, `runtime_scripts/` |
| [tests.md](tests.md) | `tests/`: unit, integration and e2e layout, fixtures, fakes, markers, counts |

## Dependency direction

Verified on the `from anima_merger.X` import lines of each package:

```
launcher.py ──> bootstrap/launch.py ──> bootstrap, runtime        (system Python: stdlib until the venv exists)
main.py ──> ui ──> viewmodel ──> jobs, guide, library, preview, history, heatmap, runtime, bootstrap, i18n, core
                    │                 └─ cli_* helpers (parsers and formats shared with the CLI)
                    └──> jobs, guide, i18n, library, preview, history, heatmap, runtime, core (quick reads)
cli.py ──> cli_* ──> core;  cli.py ──> guide (lazily), cli_events (--events)
jobs ──> core (child_output, errors), i18n, bootstrap (1 import)
preview ──> core, runtime, bootstrap, i18n, library (1 import)
library ──> core, runtime, i18n, preview (1 import);  history ──> core, library, preview, runtime, i18n
runtime ──> core, i18n;  bootstrap ──> core, runtime;  heatmap ──> core, i18n;  guide ──> core
i18n ──> core (1 import), runtime (2 imports)
core ──> i18n (1 import)
runtime_scripts ──> preview, core   (run in the runtime venv only)
```

Rules visible in the code:

- Only `ui/` and `main.py` import PySide6. `core/`, `viewmodel/`, `jobs/`, `guide/`, `library/`, `history/`,
  `preview/` and `heatmap/` are Qt-free.
- `viewmodel/` imports 30 `cli_*` modules (57 imports): the parsers and formats of the command line are
  shared with the window, so `cli_*` is not a leaf layer.
- `launcher.py` and the modules it runs before the venv exists use the standard library only:
  `runtime/data_dir.py`, `runtime/data_dir_access.py`, `runtime/paths.py`, `runtime/cache_env.py`,
  `bootstrap/lock.py`, `bootstrap/old_data.py`, `bootstrap/old_data_prompt.py`, `bootstrap/uninstall.py`,
  `core/file_lock.py`.
- Torch: 27 modules import it (25 under `core/`, 2 under `preview/`: `samplers.py`, `merge_source.py`),
  some inside functions. `grep -rln "import torch" src/anima_merger` lists them.

## Entry points

- Console script `anima-merger` = `anima_merger.cli:main` (`pyproject.toml`). With no subcommand it runs `gui`
  when a display is available.
- `python -m anima_merger` runs `__main__.py`, which calls the same `main`.
- Window: `main.py::run_gui` (imports PySide6 only when it runs); `main.py::create_window`.
- Start script: `launcher.py` at the repository root (system Python).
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
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -m e2e                    # the window only
```

## Size (`wc -l`, 2026-12-12)

| Area | Files | Lines |
|------|-------|-------|
| `src/anima_merger/**/*.py` (all) | 677 | 94,988 |
| `ui/` | 91 | 15,744 |
| `viewmodel/` | 106 | 14,543 |
| `core/` | 220 | 29,786 |
| `preview/` | 42 | 6,254 |
| `library/` | 19 | 2,819 |
| `runtime/` | 12 | 2,153 |
| `runtime_scripts/` | 6 | 1,145 |
| `history/` | 9 | 1,216 |
| `heatmap/` | 14 | 1,332 |
| `bootstrap/` | 11 | 2,111 |
| `jobs/` | 9 | 917 |
| `guide/` | 11 | 1,038 |
| `i18n/` | 5 | 338 |
| top level (`cli*.py`, `main.py`, `display.py`, ...) | 126 | 16,826 |
| `tests/**/*.py` (all) | 670 | 126,708 |
| `tests/**/test_*.py` | 600 | 121,038 |

Tests collected: 12,499 (`pytest --collect-only`): 11,577 unit, 852 e2e, 70 integration.

## Still planned

From `DOCS/milestones.md` (M5 and "Dopo la 0.1"), not built yet:

- **M5, release 0.1** (not started): the 52-block generation in the GUI; a fixed output folder in Settings;
  "Send to: Remap" in the LoRA Library for 28-block LoRAs; the Queue with short jobs, tested on screen;
  packaging; `CHANGELOG.md` (not in the repository yet); the known limits of the milestone list (a LoHa or
  LoKr that touches only blocks past 27 is reported as "not Anima" instead of "generation not supported";
  a file name with non-UTF-8 bytes is shown in two forms, terminal and CSV).
- **After 0.1:** a terminal interface in Textual (requested 2026-11-11), with the operations of the window
  and the cards of `guide/`; TIES, DARE, DELLA, train difference; automatic per-block weight optimisation;
  a LoRA active only for part of the steps; "Adjust" of detail, contrast and colour; a paper on the block
  map (not a priority).
- **CLAUDE.md layout, not present:** `tests/fixtures/` (the synthetic generator is in `tests/synthetic/`) and
  `tui/` (after 0.1). The rest of the planned tree exists: `core/remap` is the `remap_*.py` modules, and
  `core/lora_merge` the `lora_merge*.py` modules.
