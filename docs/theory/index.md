# Theory

One page per method family: the governing equations, assumptions, validity ranges, differentiation modes and
non-smooth points, limitations, and references. Each page opens with a status box that says whether the family is
implemented. A page marked Planned states what the phase will implement; it reports no result, and nothing on it is
available in the library yet.

| Page | Status |
| --- | --- |
| {doc}`records_processing` | Provenance implemented; readers and processing planned (Phase 01) |
| {doc}`intensity_measures` | Planned (Phase 02) |
| {doc}`gmms` | Planned (Phase 03) |
| {doc}`sources` | Planned (Phase 04) |
| {doc}`psha` | Planned (Phase 05) |
| {doc}`target_spectra` | Planned (Phase 06) |
| {doc}`selection` | Planned (Phase 07) |
| {doc}`stochastic` | Planned (Phase 08) |
| {doc}`differentiable_hazard` | Planned (Phase 09) |

Ground-motion model coefficients and other published tables never appear on these pages. They are read from the
verified reference registry by the code that uses them.

```{toctree}
:maxdepth: 1

records_processing
intensity_measures
gmms
sources
psha
target_spectra
selection
stochastic
differentiable_hazard
```
