# Contributing

How to set up, test and submit changes for Anima Merger Studio.
Project rules come from [CLAUDE.md](../CLAUDE.md); progress is tracked in
[milestones.md](milestones.md); the design is in [PLAN.md](../PLAN.md).

## Development environment

The project has no code yet: `pyproject.toml` and the dev setup arrive with milestone M1.
This section will then list the prerequisites and the commands to create `.venv`.

## Workflow

1. Plan the change with `/plan` (or the `ecc:planner` agent) and agree on it before coding.
2. Write the tests first, then the code (`/tdd`, agent `ecc:tdd-guide`).
3. Run all the checks listed in `CLAUDE.md` (tests with coverage, ruff, mypy, bandit).
4. Review with `/python-review` or `/code-review` and fix the CRITICAL and HIGH findings.
5. Update `DOCS/milestones.md` and, when the structure changes, `DOCS/CODEMAPS/`
   (`/update-codemaps`).
6. Commit with a conventional commit message, only when asked.

## Testing with real models

Real models are large: run manual tests under a memory cap and keep outputs outside `/tmp`:

```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
  .venv/bin/anima-merger <command> ...
```

Check `nvidia-smi` before a GPU run. Record the result of each manual exit test in
`DOCS/milestones.md`.
