# eq-hazard: differentiable seismic hazard

**An interactive book on seismic hazard and ground-motion analysis, written around eq-hazard: reference implementations in JAX, Equinox, Lineax and Optimistix, with a verification and validation suite that pins every numerical claim to a stated tolerance, scale and source.**

Each chapter of this book states the mathematics of one method family and then runs eq-hazard code that demonstrates
it, comparing the result with an exact or published value. Every number shown on a page was printed by the code cell
above it, and the notebooks are re-executed whenever the site is built.

```{admonition} Project status
:class: warning
eq-hazard is under construction. The foundation is in place: the data classes and interfaces, provenance tags, unit
handling, the reference registry, the tolerance helpers and the analytic test fixtures. Everything else (readers,
intensity measures, ground-motion models, sources, PSHA, target spectra, record selection, stochastic simulation and
differentiable hazard) is planned. Pages for planned work say so at the top and contain no results.
```

## What exists today

- **Motions with provenance.** A `Motion` record carries a provenance tag, from `MEASURED` to `SYNTHETIC_STOCHASTIC`,
  and the tag can only move toward synthetic when records are combined.
- **Reference values that refuse to guess.** Reference values and coefficients are read only through
  `reference(key)`, which raises unless the entry has been verified against a primary source.
- **Tolerances with a stated origin.** Round-off bounds follow Higham's $\gamma_n$, and every assertion logs its
  absolute magnitudes.
- **Analytic fixtures.** Closed-form motions with exactly known peak and energy. They are synthetic and are never
  described as measured.

Start with the two executed chapters of {doc}`book/getting_started`.

## How to read this book

- **Parts and chapters.** Parts are listed in the left sidebar in the order the phases will land. Part 1 is
  implemented; later parts are short pages that say which phase brings them.
- **Chapters are notebooks.** Every chapter is a Jupyter notebook shown with its saved outputs. Use the download
  button at the top of a page to get the `.ipynb`, the launch button to open it in Binder or Colab, or the GitHub
  button to see its source.
- **Running locally.** Clone the repository, run `uv sync --frozen`, then `uv run --with jupyterlab jupyter lab` and
  open any notebook under `docs/book/`. Each chapter runs on a CPU in under two minutes.
- **Reference.** After the book come the image gallery, the theory notes, the API reference, the developer standards,
  the design documents and the decision records.

## How the project works

- Every numerical claim is pinned by a test that states its tolerance, its scale and its source.
- Every ground motion carries a provenance tag, and synthetic motions are never presented as measured.
- Each phase closes with a gate that an independent verifier reviews. See {doc}`decisions/index`.

```{toctree}
:caption: Book
:hidden:

book/index
```

```{toctree}
:caption: 1. Getting Started
:hidden:

book/getting_started
```

```{toctree}
:caption: 2. Motions and Intensity Measures
:hidden:

book/motions_and_ims
```

```{toctree}
:caption: 3. Ground-Motion Models
:hidden:

book/gmms
```

```{toctree}
:caption: 4. Sources and PSHA
:hidden:

book/sources_and_psha
```

```{toctree}
:caption: 5. Targets and Selection
:hidden:

book/targets_and_selection
```

```{toctree}
:caption: 6. Stochastic Simulation
:hidden:

book/stochastic
```

```{toctree}
:caption: 7. Differentiable Hazard
:hidden:

book/differentiable_hazard
```

```{toctree}
:caption: 8. Verification
:hidden:

book/verification
```

```{toctree}
:caption: Reference
:hidden:

gallery
theory/index
api/index
dev/CODING_STANDARDS
dev/TESTING_STANDARDS
dev/TREE
design/index
decisions/index
```
