# Getting Started

This part introduces the objects that every later part builds on and the habit the library is built around: a value is
either verified or it is refused. Each chapter is an executed notebook, and the numbers you see were produced by the
code cells above them. Everything in this part uses code that exists today.

**What the part covers**

1. `Motion`, the `Provenance` tags and their combination rule, and the analytic fixtures whose peak and energy are
   known exactly. The code values are compared with the exact ones, with the logged round-off.
2. The reference registry. `reference("standard_gravity")` is refused because the entry is UNVERIFIED, and so is a
   unit conversion that needs it. The same chapter shows the empty model registry and the tolerance helpers.

**Prerequisites**

Python and NumPy. No prior JAX experience is assumed. Familiarity with response spectra is not needed yet; they arrive
in {doc}`motions_and_ims`.

```{toctree}
:numbered:
:maxdepth: 1

getting_started/01_motions_and_provenance
getting_started/02_references_refuse_unverified
```
