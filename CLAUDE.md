See @README.md — it is the project spec and working rules.

Locked decisions and frozen pass rules: @DECISIONS.md (overrides the README where they differ).

**Start here:** @docs/PLAN.md — current status (327 tests passing) and the step-by-step plan to the final report due 22 Dec 2026. Continue from the first unfinished step.

Environment: Windows laptop, Python 3.13 venv at `.venv`. Run tests with `.venv\Scripts\python -m pytest -q`. Data is in `data/` (committed; `.npz` via Git LFS, verify with `sha256sum -c data/SHA256SUMS`); runs are in `runs/` (committed; checkpoints `*.eqx` via Git LFS).
