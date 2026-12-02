# Tooling decisions

## uv

uv is pinned `==0.13.8` (`[tool.uv] required-version` in `pyproject.toml` and `version: "0.13.8"` in every
workflow). The anaconda uv 0.6.12 on this machine must not be used. Use `C:\Users\visha\.local\bin` (put it first on
PATH, for example `export PATH="/c/Users/visha/.local/bin:$PATH"`) and check that `uv --version` prints 0.13.8 before
any `uv sync` or `uv lock`.

## Autorun budget (`scripts/autorun.sh`, disposable container only)

| Variable | Value | Meaning |
| --- | --- | --- |
| EQHAZARD_TOTAL_BUDGET_USD | 300 | cumulative cap across sessions; autorun stops when it is reached |
| EQHAZARD_SESSION_BUDGET_USD | 25 | cap for a single session |

Both values are placeholders. Observed spend is recorded here after Phase 0 and after Phase 1, and the human then
revises the budgets from the observed cost per phase.

| Phase | Observed spend (USD) | Date |
| --- | --- | --- |
| 00 | not yet recorded | |
| 01 | not yet recorded | |

## Sphinx

`suppress_warnings = ["ref.python"]` in `docs/conf.py` suppresses only the ambiguous-cross-reference category that
Napoleon produces from return-type prose. All other warnings are errors under `-W`.
