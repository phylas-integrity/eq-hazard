# Reference and oracle-difference decisions

This file records (a) bands and validation rulings for criteria that compare against registry values, (b) every
difference between an eq-hazard result and an oracle (pygmm, OpenQuake via Docker) that exceeds the round-off bound,
and (c) the measured discrepancy of diagnostic comparisons (gates.md rule 5). This file never changes a registry value
or status: the provenance-auditor owns `src/eqhazard/references/registry.toml`. Agreement with an oracle is evidence,
not verification (gates.md rule 4).

## Oracle-difference log format

```text
## <YYYY-MM-DD> <registry key or model> vs <oracle and version or image digest>
- Test: <node id>
- Compared: <quantity, periods or levels, n cells or points, dtype>
- Largest difference: abs=<..> rel=<..> at <cell or period>; round-off bound=<..>
- Explanation: <cited cause, or "unexplained; table re-read from source once more">
- Confirming test: <node id that measured the explanation>
- Outcome: <table unchanged | table re-read, unchanged | table corrected via write_table.py with reason>
```

## Diagnostic comparison log format (gates.md rule 5)

```text
## <YYYY-MM-DD> <comparison, e.g. stochastic simulation vs empirical GMM median>
- Artifact: <artifacts/ path>
- Discrepancy per period: <values with units and sample size>
- Cited explanation: <reference>
- Model parameters adjusted to reduce it: no
```

No entries yet (Phase 0).
