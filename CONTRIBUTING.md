# Contributing

The rules for working in this repository are in `KICKOFF.md` (operating rules), `CLAUDE.md` (commands and pitfalls) and
`docs/dev/` (coding and testing standards). The gates are described in `docs/decisions/gates.md`.

## Commits

- The message format is `<phase>/<module>: <what> | tests: <n> passed | evidence: <key magnitudes>`.
- Commit messages carry no trailers of any kind: no `Co-Authored-By`, no `Generated with` line, no session links. This
  holds for every contributor and every tool. `tests/harness/test_commit_messages.py` checks `git log`.
- One green test, one commit. Never use `--no-verify`, force-push, rebase or rewrite history.

## Publishing

The local repository is the private working repository. It never pushes and has no remote. Publishing happens only
through `scripts/export_public.sh`, run by the human, which writes a one-commit snapshot without `.claude/`,
`CLAUDE.md`, `data_external/` or the gitignored part of `artifacts/`.

## Tests and references

- Tolerances come only from `eqhazard.testing.tolerances`; never loosen one to make a test pass.
- Reference values and coefficients come only from `reference("key")`; never type one into code or a test.
- Licensed data (PEER NGA-West2 records and flatfiles) never enters git.
- Prose in docs, docstrings and messages contains no em-dashes.
