# Tolerance decisions

`src/eqhazard/testing/tolerances.py`, this file and `gates.md` are human-owned after Phase 0. An agent never edits
them. To change a tolerance, an agent writes a proposal with its theory citation in `BLOCKERS.md`; the human applies
the change here and in `tolerances.py` in one commit. `protect-paths.sh` and `guard_tests.py` enforce this.

## Phase 0: initial policy (imported from cfdlab)

| Constant | Value | Basis |
| --- | --- | --- |
| C_ROUNDOFF | 10.0 | safety factor on gamma_n = n u / (1 - n u) (Higham 2002, Lemma 3.1) |
| ORDER_SLACK | 0.15 | allowed absolute deviation of the observed order |
| MIN_LEVELS | 3 | asymptotic levels required for an order fit |
| PLATEAU_FACTOR | 100.0 | levels with errors below 100 x the round-off floor are excluded and logged |
| N_SIGMA | 5.0 | statistical tests: mean within 5 standard errors |
| MIN_R2_EXP | 0.95 | quality of the log-linear fit for spectral convergence |

The import record and the sha256 of the adapted file are in `harness.md`.
