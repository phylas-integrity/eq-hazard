# Dependency decisions

## JAX stack pins

Identical to the `pyproject.toml` of phylas-integrity/cfdlab at commit 0284b8e, so that both repositories can share an
environment. Upgrades happen in a dedicated commit in both repositories.

| Package | Pin | Reason |
| --- | --- | --- |
| jax | ==0.12.0.1 | numerics and AD core; version proven against the cfdlab suite |
| jaxlib | ==0.12.0.1 | must match jax exactly |
| equinox | ==0.13.8 | abstract/final `eqx.Module` classes, `error_if`, `debug.assert_max_traces` |
| lineax | ==0.1.1 | linear solves with implicit differentiation |
| optimistix | ==0.1.0 | root finding and minimisation with implicit differentiation |
| jaxtyping | ==0.3.11 | shape and dtype annotations checked by the import hook |
| beartype | ==0.23.1 | runtime checker behind the jaxtyping hook (dev group) |
| uv | ==0.13.8 | `[tool.uv] required-version`; reproducible lock; see `tooling.md` |

Other runtime dependencies (numpy, scipy, sympy, h5py, pooch, pydantic, typer) are unpinned in `pyproject.toml` and
fixed by `uv.lock`. Any difference from cfdlab's pins found later is recorded here.

## Optional extras

The `seed` extra (obspy) is not enabled by default. Its license is checked by `scripts/license_gate.py --all` before it
is ever enabled; if the check fails, the extra is dropped and the decision recorded here.

## OpenQuake oracle image

```text
openquake_image_digest = UNSET
```

This value is set by the human. Until it is set, `scripts/oracle/run_openquake.sh` refuses to run and `oracle`
criteria stay pending with their commands queued. A tag is never substituted for a digest.

## New dependencies

A new dependency needs an entry here with its reason and must pass `scripts/license_gate.py` first.
