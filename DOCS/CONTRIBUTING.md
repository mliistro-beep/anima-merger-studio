# Contributing

How to set up, test and submit changes for Anima Merger Studio.
Project rules come from [CLAUDE.md](../CLAUDE.md); progress is tracked in
[milestones.md](milestones.md); the design is in [PLAN.md](../PLAN.md).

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

Checks (all must pass before a commit; the same list is in [CLAUDE.md](../CLAUDE.md)):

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

The Claude Code `post:quality-gate` hook runs `ruff` from PATH: keep the system-wide version
equal to the one pinned in `pyproject.toml` (`pipx install ruff==0.17.1`).

## Workflow

1. Plan the change with `/plan` (or the `ecc:planner` agent) and agree on it before coding.
2. Write the tests first, then the code (`/tdd`, agent `ecc:tdd-guide`).
3. Run all the checks listed in `CLAUDE.md` (tests with coverage, ruff, mypy, bandit).
4. Review with `/python-review` or `/code-review` and fix the CRITICAL and HIGH findings.
5. Update `DOCS/milestones.md` and, when the structure changes, `DOCS/CODEMAPS/`
   (`/update-codemaps`). After a change to an option card, write the user manual again with
   `.venv/bin/python tools/manual.py` (the e2e test `test_manual_drift.py` fails until you do).
6. Commit with a conventional commit message, only when asked.

## Testing with real models

Real models are large: run manual tests under a memory cap and keep outputs outside `/tmp`:

```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
  .venv/bin/anima-merger <command> ...
```

Check `nvidia-smi` before a GPU run. Record the result of each manual exit test in
`DOCS/milestones.md`.
