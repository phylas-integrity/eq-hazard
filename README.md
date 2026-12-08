# eq-hazard

**Differentiable seismic hazard and ground-motion reference implementations in JAX, Equinox, Lineax and Optimistix, with a verification and validation suite that pins every numerical claim to a stated tolerance, scale and source.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![fast](https://github.com/phylas-integrity/eq-hazard/actions/workflows/fast.yml/badge.svg?branch=main)](https://github.com/phylas-integrity/eq-hazard/actions/workflows/fast.yml)
[![Docs](https://github.com/phylas-integrity/eq-hazard/actions/workflows/docs.yml/badge.svg?branch=main)](https://phylas-integrity.github.io/eq-hazard/)
[![JAX](https://img.shields.io/badge/JAX-Equinox%20%7C%20Lineax%20%7C%20Optimistix-5e97f6)](https://github.com/patrick-kidger/equinox)
[![Status: research code](https://img.shields.io/badge/status-research%20code-orange)](#status)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230?logo=ruff&logoColor=white)](https://github.com/astral-sh/ruff)

Documentation: <https://phylas-integrity.github.io/eq-hazard/>

<p align="center">
  <img src="docs/_static/img/pipeline.svg" alt="eq-hazard architecture: implemented foundation packages and the planned method pipeline from records and provenance to contracts" width="900">
</p>

eq-hazard is intended as teaching-quality reference code, a research testbed for differentiable hazard and
ground-motion uncertainty quantification, and a benchmark suite checked against published verification problems. It is
under construction. Today the repository contains the verification harness and its building blocks (interfaces, unit
conversions, tolerance helpers, a provenance-checked reference registry, a model registry, ground-motion provenance
tags and analytic fixture motions). The hazard and ground-motion methods in the diagram above are planned and are not
yet implemented; the [status table](#status) says exactly where each phase stands.

## Gallery

The figures below are real output of eq-hazard code that exists today. They are analytic fixtures and a provenance
rule table, not earthquake records. Regenerate them with
`uv run --extra plot python scripts/figures/make_readme.py` (CPU, a few seconds, deterministic). The captions repeat in
[docs/gallery.md](docs/gallery.md).

![Analytic fixture motions with exact peak and energy values](docs/_static/img/fig_fixture_motions.png)
*Six analytic fixture motions from `eqhazard.testing.motions`, all `SYNTHETIC_STOCHASTIC`, dt = 0.01 s, n = 500,
amplitude A = 2 m/s^2: harmonic (2 Hz), damped harmonic (2 Hz, zeta = 0.05), linear chirp (1 to 8 Hz), sine burst
(2 Hz, 3 cycles, starting at sample 100), boxcar (100 samples from sample 150) and impulse (sample 200). Method: closed
form evaluation of each formula; the annotated peak and discrete energy come from `exact_ims`, and the script asserts
they equal the values computed from the sampled series. Data path: generated in memory by
`scripts/figures/make_readme.py`, no data files are read. Provenance: synthetic analytic fixtures; none of these are
measured or recorded ground motions.*

![combine over every pair of provenance tags](docs/_static/img/fig_provenance_combine.png)
*`eqhazard.motion.provenance.combine` evaluated for all 25 ordered pairs of the five tags. Rule: the result is the most
synthetic tag on the scale `MEASURED` < `SCALED_MEASURED` < `SPECTRALLY_MATCHED` < `SYNTHETIC_PHYSICS` <
`SYNTHETIC_STOCHASTIC`; the script asserts symmetry and the maximum rule for every pair. Data path: no motion data,
the tag table only. Provenance: a rule table, not a measurement.*

## Installation

eq-hazard uses [uv](https://docs.astral.sh/uv/) 0.13.8 with a locked environment (`uv.lock`); Python 3.12 or newer (the lock is exercised on 3.13).

```bash
uv sync --frozen                          # library and development tools
uv run pytest -m "not slow and not gpu and not network and not oracle and not licensed_data"   # fast tier
uv run python scripts/gate.py --status    # phase and criterion status
```

Optional extras (`seed`, `uq`, `plot`) are declared in `pyproject.toml`; the default environment does not install them.
Runnable examples of the implemented pieces are in `examples/`.

## Precision

eq-hazard does not enable 64-bit JAX on import, so arrays are float32 by default, and the library is written to be
dtype-generic. Verification runs in float64. Enable x64 before importing eqhazard:

```python
import jax

jax.config.update("jax_enable_x64", True)  # before importing eqhazard and before any array is created

import eqhazard
```

`eqhazard.config.enable_x64()` does the same. The test suite does it in `tests/conftest.py`.

## Package layout

Every package under `src/eqhazard`. A package marked Planned is an empty module that names the phase that fills it.

| Package | Content | Phase | Status |
| --- | --- | --- | --- |
| `core`, `config` | abstract interfaces, `Motion`, unit conversions, configuration | 00 | Implemented |
| `testing` | tolerance helpers, invariant catalog, strategies, analytic fixture motions | 00 | Implemented |
| `references` | provenance-checked `reference(key)` over `registry.toml` | 00 | Implemented |
| `registry` | model registry entries | 00 | Implemented |
| `motion` | `provenance` (tags, `combine`, `after_scaling`, `mix`); baseline, resampling, filters | 01 | `motion.provenance` Implemented; the rest Planned, Phase 01 |
| `io` | PEER AT2, COSMOS, text, miniSEED, HDF5 readers | 01 | Planned, Phase 01 |
| `im` | SDOF response, response spectra, RotD, PGA/PGV/PGD, Arias, durations, Fourier spectra | 02 | Planned, Phase 02 |
| `gmm`, `gmm.correlation` | NGA-West2 ground-motion models, correlation, logic trees | 03 | Planned, Phase 03 |
| `source` | rupture geometry, distances, magnitude scaling, magnitude-frequency distributions | 04 | Planned, Phase 04 |
| `psha` | hazard integral, curves, UHS, deaggregation, logic trees | 05 | Planned, Phase 05 |
| `target` | conditional and code spectra | 06 | Planned, Phase 06 |
| `select` | record scaling and selection | 07 | Planned, Phase 07 |
| `stochastic`, `stochastic.rdk` | stochastic point-source and site-based simulation, random vibration theory | 08 | Planned, Phase 08 |
| `uq` | logic-tree sampling, fractiles, Laplace approximation, sensitivities | 09 | Planned, Phase 09 |
| `contracts`, `physics`, `cli` | versioned schemas, SW4 and SPECFEM readers, command line | 10 | Planned, Phase 10 |
| `benchmarks` | benchmark runner with provenance JSON | 11 | Planned, Phase 11 |

## Verification method

- **Tolerances** come only from `eqhazard.testing.tolerances`: round-off bounds `C gamma(n_ops) scale`, convergence
  orders with a fixed slack, Taylor slopes, statistical checks in standard errors, and bands. Tests never write a
  literal `rtol` or `atol`.
- **References** are read only through `reference(key)`, which refuses any entry that is `UNVERIFIED`. An entry is
  verified only when it is derived inside the test, or tabulated from a primary source with locator, quote and file
  hash. Keys that cannot be verified block their criterion rather than being guessed.
- **Coefficient tables** are entered twice by independent routes and compared (double entry), and carry a sha256 of the
  data file.
- **Provenance**: every ground motion carries a tag (`MEASURED`, `SCALED_MEASURED`, `SPECTRALLY_MATCHED`,
  `SYNTHETIC_STOCHASTIC`, `SYNTHETIC_PHYSICS`) that every transform propagates. Synthetic motions are never labelled,
  summarized or plotted as measured.
- **Oracles**: pygmm and OpenQuake (run in Docker) are used only as external comparisons. Agreement with an oracle is
  evidence, not verification.
- **Gates**: each phase closes with `scripts/gate.py --check`, then a review by an independent verifier, then a
  `gate-NN` tag. No phase is called passed until its verifier verdict is recorded.

## Status

Output of `uv run python scripts/gate.py --status` on 2026-12-02. That command is authoritative; this table is a dated
copy.

| Phase | Scope | CPU criteria passed | State |
| --- | --- | --- | --- |
| 00 | harness, standards, documentation skeleton | 0 / 16 recorded | not passed (gate check in progress) |
| 01 | motions, provenance, readers, processing | 0 / 8 | not passed |
| 02 | SDOF response and intensity measures | 0 / 8 | not passed |
| 03 | ground-motion models | 0 / 8 | not passed |
| 04 | sources and magnitude scaling | 0 / 5 | not passed |
| 05 | PSHA | 0 / 8 | not passed |
| 06 | target spectra | 0 / 5 | not passed |
| 07 | record selection | 0 / 4 | not passed |
| 08 | stochastic simulation | 0 / 8 | not passed |
| 09 | uncertainty quantification | 0 / 4 | not passed |
| 10 | contracts and command line | 0 / 5 | not passed |
| 11 | benchmarks, wheel, book, gallery | 0 / 4 | not passed |

No phase has passed its gate. Phase 01 contains some early pieces (provenance tags, analytic fixtures) that exist ahead
of its gate; they are listed as implemented above, but Phase 01 itself is not passed. Criteria marked `gpu`, `oracle`
or `licensed_data` run on dedicated hardware or need data the user supplies (`scripts/vast/`, `scripts/oracle/`).

## Repository map

| Path | Purpose |
| --- | --- |
| `src/eqhazard/` | library |
| `tests/` | `unit/`, `verification/`, `validation/`, `invariants/`, `ad/`, `regression/`, `perf/`, `harness/` tiers |
| `examples/` | runnable scripts for the implemented pieces |
| `docs/` | Sphinx site: `theory/` method pages, `api/` reference, `design/` per-phase contracts, `decisions/` rulings, `gallery.md` |
| `docs/_static/img/` | committed figures and the pipeline diagram |
| `scripts/figures/` | figure generators (`make_readme.py`) |
| `phase_gates.json` | criteria and their state (written only by `scripts/gate.py`) |
| `artifacts/gates/` | gate evidence and verifier verdicts |
| `scripts/` | `gate.py`, `guard_tests.py` (test-weakening guard), `regen_golden.py`, license gate, GPU queue, oracle runner |
| `CONTRIBUTING.md`, `NOTICE`, `CHANGELOG.md`, `CITATION.cff`, `SECURITY.md` | project files |

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The code contains no GPL or AGPL code; method references are
listed in NOTICE.
