# eq-hazard

**Differentiable seismic hazard and ground-motion reference implementations in JAX, Equinox, Lineax and Optimistix, with a verification and validation suite that pins every numerical claim to a stated tolerance, scale and source.**

[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![fast](https://github.com/phylas-integrity/eq-hazard/actions/workflows/fast.yml/badge.svg?branch=main)](https://github.com/phylas-integrity/eq-hazard/actions/workflows/fast.yml)
[![Docs](https://github.com/phylas-integrity/eq-hazard/actions/workflows/docs.yml/badge.svg?branch=main)](https://phylas-integrity.github.io/eq-hazard/)
[![JAX](https://img.shields.io/badge/JAX-Equinox%20%7C%20Lineax%20%7C%20Optimistix-5e97f6)](https://github.com/patrick-kidger/equinox)
[![Status: research code](https://img.shields.io/badge/status-research%20code-orange)](#status)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230?logo=ruff&logoColor=white)](https://github.com/astral-sh/ruff)

Documentation: <https://phylas-integrity.github.io/eq-hazard/>

eq-hazard is intended as teaching-quality reference code, a research testbed for differentiable hazard and
ground-motion uncertainty quantification, and a benchmark suite checked against published verification problems. It is
under construction: Phase 0 (harness, standards, documentation skeleton) is the only work in place, and the method
packages listed below are empty modules that name the phase that fills them.

## Gallery

No gallery images exist yet. Figures are generated from eq-hazard runs only (`scripts/figures/make_readme.py`) and
arrive in Phase 11. Each caption will state the provenance of the motions behind it.

## Installation

eq-hazard uses [uv](https://docs.astral.sh/uv/) 0.13.8 with a locked environment (`uv.lock`) and Python 3.13.

```bash
uv sync --frozen                          # library and development tools
uv run pytest -m "not slow and not gpu and not network and not oracle and not licensed_data"   # fast tier
uv run python scripts/gate.py --status    # phase and criterion status
```

Optional extras (`seed`, `uq`, `plot`) are declared in `pyproject.toml`; the default environment does not install them.

## Precision

eq-hazard does not enable 64-bit JAX on import, so arrays are float32 by default. Verification runs in float64.
Enable x64 before importing eqhazard:

```python
import jax

jax.config.update("jax_enable_x64", True)  # before importing eqhazard and before any array is created

import eqhazard
```

`eqhazard.config.enable_x64()` does the same. The test suite does it in `tests/conftest.py`.

## Package layout

| Package | Content | Filled in phase |
| --- | --- | --- |
| `core`, `config` | abstract interfaces, unit conversions, configuration | 0 |
| `testing`, `references`, `registry` | tolerance helpers, provenance-checked `reference(key)`, model registry | 0 |
| `motion`, `io` | `Motion` with provenance tag, baseline, resampling, filters; PEER AT2, COSMOS, text, miniSEED, HDF5 | 1 |
| `im` | SDOF response, response spectra, RotD, PGA/PGV/PGD, Arias, durations, Fourier spectra | 2 |
| `gmm` | NGA-West2 ground-motion models, correlation, logic trees | 3 |
| `source` | rupture geometry, distances, magnitude scaling, magnitude-frequency distributions, sources | 4 |
| `psha` | hazard integral, curves, UHS, deaggregation, logic trees | 5 |
| `target`, `select` | conditional spectra, code spectra, record scaling and selection | 6, 7 |
| `stochastic` | stochastic point-source and site-based simulation, random vibration theory | 8 |
| `uq` | logic-tree sampling, fractiles, Laplace approximation, sensitivities | 9 |
| `contracts`, `physics`, `cli` | versioned schemas, SW4 and SPECFEM readers, command line | 10 |
| `benchmarks` | benchmark runner with provenance JSON | 11 |

## Verification method

- **Tolerances** come only from `eqhazard.testing.tolerances`: round-off bounds `C gamma(n_ops) scale`, convergence
  orders with a fixed slack, Taylor slopes, statistical checks in standard errors, and bands. Tests never write a
  literal `rtol` or `atol`.
- **References** are read only through `reference(key)` from `src/eqhazard/references/registry.toml`, and only when
  VERIFIED: derived inside the test, or tabulated from a primary source with locator, quote and file hash. Keys that
  cannot be verified block their criterion rather than being guessed.
- **Provenance**: every ground motion carries a tag (`MEASURED`, `SCALED_MEASURED`, `SPECTRALLY_MATCHED`,
  `SYNTHETIC_STOCHASTIC`, `SYNTHETIC_PHYSICS`) that every transform propagates. Synthetic motions are never labelled,
  summarized or plotted as measured.
- **Oracles**: pygmm and OpenQuake (run in Docker) are used only as external comparisons. Agreement with an oracle is
  evidence, not verification.
- **Gates**: each phase closes with `scripts/gate.py --check`, an independent verifier review, then `--mark` and a
  `gate-NN` tag. Decisions are recorded in `docs/decisions/`; open blocks are listed in `BLOCKERS.md`; the build log is
  `PROGRESS.md`.

## Status

`uv run python scripts/gate.py --status` is authoritative. The table below is a placeholder until the gate file is
initialised and is regenerated from that command.

| Phase | Scope | State |
| --- | --- | --- |
| 00 | harness, standards, documentation skeleton | in progress |
| 01 | motions, provenance, readers, processing | not started |
| 02 | SDOF response and intensity measures | not started |
| 03 | ground-motion models | not started |
| 04 | sources and magnitude scaling | not started |
| 05 | PSHA | not started |
| 06 | target spectra | not started |
| 07 | record selection | not started |
| 08 | stochastic simulation | not started |
| 09 | uncertainty quantification | not started |
| 10 | contracts and command line | not started |
| 11 | benchmarks, wheel, book, gallery | not started |

Criteria marked `gpu`, `oracle` or `licensed_data` run on dedicated hardware or need data the human supplies
(`scripts/vast/`, `scripts/oracle/`).

## Repository map

| Path | Purpose |
| --- | --- |
| `src/eqhazard/` | library |
| `tests/` | `unit/`, `verification/`, `validation/`, `invariants/`, `ad/`, `regression/`, `perf/`, `harness/` tiers |
| `docs/design/` | per-phase contracts; `docs/decisions/` rulings; `docs/api/` API reference; `docs/theory/` method pages |
| `phase_gates.json` | criteria and their state (written only by `scripts/gate.py`) |
| `artifacts/gates/` | gate evidence and verifier verdicts |
| `scripts/` | `gate.py`, `guard_tests.py` (test-weakening guard), `regen_golden.py`, license gate, GPU queue, oracle runner |
| `KICKOFF.md`, `CONTRIBUTING.md` | development rules |

## License

Apache-2.0; see `LICENSE`. Third-party methods and sources are acknowledged in `NOTICE`.
