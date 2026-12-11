# Examples

Three small runnable scripts. Each is deterministic, CPU only, takes seconds and uses only code that exists
in the package today. Run them from the repository root after `uv sync --frozen`.

## 01 Analytic motions

```
uv run python examples/01_analytic_motions.py
```

Builds the six analytic fixture motions (harmonic, damped harmonic, impulse, boxcar, linear chirp, sine
burst) in float64. For each it prints the provenance tag and source, the exactly known peak, the peak
computed from the `Motion` array and their absolute difference. Expected shape, one block per fixture:

```
harmonic
  provenance : SYNTHETIC_STOCHASTIC
  source     : analytic:harmonic
  exact peak     : 2.000000000000
  computed peak  : 2.000000000000
  |difference|   : 0.000e+00
```

Every fixture is `SYNTHETIC_STOCHASTIC` with source `analytic:<name>`. None of them is measured data. The
sine burst has only an upper bound on its sampled peak, so its block prints a bound instead.

## 02 Provenance rules

```
uv run python examples/02_provenance_rules.py
```

Prints `combine(a, b)` for all 25 ordered pairs of tags (the most synthetic tag wins), the `after_scaling`
map, and `MotionSuite.provenance_mix()` for a suite that mixes tags. The output ends with a dictionary of
tag name to count; a mixed suite is never collapsed to one label.

## 03 Unverified references refuse

```
uv run python examples/03_unverified_references_refuse.py
```

Iterates over every key in the shipped reference registry and calls `reference(key)`. Each entry that is not yet
`VERIFIED` raises `UnverifiedReference`; the script prints the primary source each one is waiting for, shows the
verified ones as `ACCEPTED` and ends with a `Refused N of M references.` line. This is deliberate: no value is entered from
memory, so nothing can pass on an unchecked number.

## Tests

`tests/unit/test_examples.py` runs each script in a subprocess and checks its exit code and key output lines.
