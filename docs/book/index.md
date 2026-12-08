# Book

The book has eight parts, listed in the left sidebar. Each part is one directory under `docs/book/` holding numbered
notebooks (`docs/book/<part>/NN_*.ipynb`), executed on a CPU in under two minutes, with their outputs saved.

| Part | Subject | Status |
| --- | --- | --- |
| 1. {doc}`getting_started` | Motions, provenance, references that refuse unverified values | Implemented, 2 chapters |
| 2. {doc}`motions_and_ims` | Response spectra and other intensity measures | Planned, Phase 02 |
| 3. {doc}`gmms` | Ground-motion models | Planned, Phase 03 |
| 4. {doc}`sources_and_psha` | Sources, magnitude-frequency distributions, hazard curves | Planned, Phases 04 and 05 |
| 5. {doc}`targets_and_selection` | Target spectra and record selection | Planned, Phases 06 and 07 |
| 6. {doc}`stochastic` | Stochastic ground-motion simulation | Planned, Phase 08 |
| 7. {doc}`differentiable_hazard` | Gradients, logic trees and coverage | Planned, Phase 09 |
| 8. {doc}`verification` | Benchmarks and the verification method | Planned, Phase 11 |

A part that is not implemented has a single short page and no notebook. A chapter appears only when the code it
demonstrates exists and has been run.

## Conventions

- Accelerations are in m/s^2 internally. Distances are in km, periods in s and $V_{S30}$ in m/s.
- Natural logarithms are used for ground-motion means and standard deviations.
- Every motion shown has a provenance tag. The analytic fixtures used in the chapters are synthetic constructions with
  closed-form intensity measures; they are never presented as recordings.
