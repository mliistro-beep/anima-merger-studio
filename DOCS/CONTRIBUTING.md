# Contributing

How to set up, test and submit changes for Anima Merger Studio.
The project rules are below; progress is tracked in [milestones.md](milestones.md) and the design
is in [PLAN.md](../PLAN.md) (both in Italian).

## Project rules

Code organization:

- Many small files over few large ones: 200-400 lines is typical, 800 the most; organize by
  feature, not by type.
- `core/` never imports Qt: every operation can be called from the command line and from tests.
- The architecture of Anima (key prefixes, blocks, names of the LoRA modules) is described in
  [anima-format.md](anima-format.md) and lives in the code only in the profiles of `core/arch/`.

Code style:

- Immutability: frozen dataclasses and pydantic models, `replace()` returns new objects. Qt
  widgets, QObject state and objects that hold an open file are the only mutable parts.
- No `print()` in `src/` (ruff T20), except the command line output in `cli.py` and
  `cli_blockmap.py`.
- Expected failures become typed exceptions; never a bare `except` or a silently swallowed error.
- Input is validated with pydantic at the boundaries: settings files, recipes, form values and
  safetensors metadata read back from disk.
- English for code, comments, interface texts and the docs under `DOCS/CODEMAPS`; no emojis.

Tests:

- Tests first, then the code; at least 80% coverage (`ui/`, `main.py` and `runtime_scripts/` are
  left out of the measure).
- Unit tests on tiny synthetic models with the real Anima key layout (`tests/unit/`), integration
  tests for files, threads and the installer (`tests/integration/`), E2E tests that drive the real
  window with pytest-qt and `QT_QPA_PLATFORM=offscreen` (`tests/e2e/`).
- Numeric properties are tested explicitly: weight 0 gives A unchanged, weight 1 gives B, extract
  then apply at full rank gives back the source within a tolerance.

Explanations for the user:

- Every feature, option, limit, warning and error the user can meet is explained in plain words:
  what it does, the likely effect on the result, when to use it, and a reliability label (certo,
  probabile or da verificare su Anima). This is part of "done". The texts live in `guide/` as data,
  in English and Italian.
- An error message says what is wrong and what the user can do, not only the technical cause.

Security:

- No secrets: no accounts, tokens or API keys.
- Model files are read only as `.safetensors`; pickle-based formats are never loaded.
- Subprocesses are started with argument lists, never through a shell.
- Output is written to `*.partial` and renamed only when the job completes; source files are never
  overwritten.
- Every path and value from the user, the settings files or file metadata is validated, and
  `bandit -c pyproject.toml -r src` must show no new findings.

## Development environment

Prerequisites: Python 3.12 or newer (the project is developed on 3.14). torch is a runtime
dependency (`torch>=2.9`, the first release with Python 3.14 wheels), together with numpy
(torch warns at every import without it); no GPU is needed.

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev]"
.venv/bin/pip install -U setuptools
```

The CPU wheel goes first on purpose: the tests need no GPU, and the default CUDA build of torch
is several GB. Check with `.venv/bin/python -c "import torch; print(torch.version.cuda)"`, which
must print `None`. The CPU index serves an old setuptools (78.1.0, with known advisories), so run
`.venv/bin/pip install -U setuptools` afterwards; `pip-audit` must then report no vulnerabilities.
`pip-audit` cannot check the CPU build of torch (its `+cpu` version is not on PyPI): when torch is
upgraded, read the torch security advisories on GitHub
(`https://github.com/pytorch/pytorch/security/advisories`) by hand. The exact versions the app
installs for users are pinned by the runtime installer, not by `pyproject.toml`, which only sets
the lowest versions that work.

Checks (all must pass before a commit):

| Command | Description |
|---------|-------------|
| `.venv/bin/pytest --cov` | Run all tests with coverage; fails under 80% |
| `.venv/bin/ruff check src tests` | Lint (rules E, F, W, I, B, UP, SIM, T20; line length 100) |
| `.venv/bin/ruff format src tests` | Format the code |
| `.venv/bin/mypy` | Strict type check of `src/` |
| `.venv/bin/bandit -c pyproject.toml -r src` | Security static analysis (tests excluded) |
| `.venv/bin/pip-audit` | Check installed dependencies for known vulnerabilities |

Tests marked `integration` read real Anima files from the folders listed in
`ANIMA_MERGER_TEST_MODELS` (separated by `:`); without the variable they are skipped:

```bash
ANIMA_MERGER_TEST_MODELS=~/Modelli/Anima:~/LoRA/Anima .venv/bin/pytest -m integration
```

## Workflow

1. Plan the change and agree on it before coding.
2. Write the tests first, then the code.
3. Run all the checks listed above (tests with coverage, ruff, mypy, bandit).
4. Have the change reviewed and fix the critical and high findings.
5. Update `DOCS/milestones.md` and, when the structure changes, `DOCS/CODEMAPS/`. After a
   change to an option card, write the user manual again with `.venv/bin/python tools/manual.py`
   (the e2e test `test_manual_drift.py` fails until you do).
6. Commit with a conventional commit message.

## Testing with real models

Real models are large: run manual tests under a memory cap and keep outputs outside `/tmp`:

```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
  .venv/bin/anima-merger <command> ...
```

Check `nvidia-smi` before a GPU run. Record the result of each manual exit test in
`DOCS/milestones.md`.
