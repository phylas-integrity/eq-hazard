# eq-hazard

**Differentiable seismic hazard and ground-motion reference implementations in JAX, Equinox, Lineax and Optimistix, with a verification and validation suite that pins every numerical claim to a stated tolerance, scale and source.**

eq-hazard is under construction. Phase 0 (harness, standards, documentation skeleton) is the only work in place. Every
theory page and book chapter below is a stub that names the phase that fills it, and nothing here reports a result
that has not been run.

## How the project works

- Every numerical claim is pinned by a test that states its tolerance, its scale and its source.
- Reference values and coefficients are read only through `reference(key)`, and only when verified against a primary
  source.
- Every ground motion carries a provenance tag, and synthetic motions are never presented as measured.
- Each phase closes with a gate that an independent verifier reviews. See {doc}`decisions/index`.

```{toctree}
:caption: Contents
:hidden:

book/index
gallery
theory/index
api/index
dev/CODING_STANDARDS
dev/TESTING_STANDARDS
dev/TREE
design/index
decisions/index
```
