# Testing standards

## Tiers
| Tier | Marker | Content | Runs |
| --- | --- | --- | --- |
| Unit | unit | every public function: shapes, dtypes, edge cases, invalid input raises, jit/eager/vmap agreement, no retracing (eqx.debug.assert_max_traces), no tracer leaks (jax.checking_leaks) | every commit |
| Verification | verification | closed-form solutions (Nigam-Jennings SDOF, Cornell hazard), derived references, observed order, PEER PSHA verification sets | every commit (smoke), nightly (full) |
| Invariants | invariants | generated from the registry x CATALOG | every commit |
| Validation | validation | published benchmarks and developer check values within registry bands | nightly |
| Differentiability | ad | Taylor slopes, dot-product adjoint tests, closed-form gradients, declared modes only, undeclared modes raise | every commit (smoke), nightly |
| Regression | regression | pytest-regressions num_regression goldens with policy tolerances | nightly |
| Performance | perf | trace counts, compile vs run time, memory scaling, GPU variants | nightly, Vast.ai |

## Tolerance policy (eqhazard.testing.tolerances is the only source)
- Round-off: atol = C * gamma(n_ops) * scale, gamma(n) = n u / (1 - n u), u = eps/2 (Higham 2002), C = 10.
- Convergence: >= 3 asymptotic levels, |p_obs - p| <= 0.15, monotone errors; levels below 100 x the round-off floor are excluded and logged.
- Spectral convergence: log-linear decay in N with R^2 >= 0.95 above the floor.
- Validation: registry value and band; band_kind "published" or "proposed" (proposed bands need a decision entry).
- Statistical: |mean - target| <= 5 SE with fixed seeds; n, mean and SE logged.
- Every helper logs absolute magnitudes to artifacts/test_metrics.jsonl.

## Unit-test checklist for every public function
1. Correct value on a hand-computable case.
2. Shape and dtype contract (jaxtyping hook) including batch via vmap.
3. jit and eager agree; float32 input stays float32, float64 stays float64.
4. Invalid static config raises ValueError with a useful message.
5. If differentiable: check_grads in float64 at order 1 (and 2 where declared), plus a Taylor test (check_grads tests one random direction only).
6. No retracing on repeated calls with same shapes.

## Class hierarchy test (tests/unit/core/test_class_hierarchy.py)
Walk all subclasses of the abstract interfaces in eqhazard. Assert: (a) a class with no abstract members has no subclasses (final); (b) no subclass redefines a method that is concrete in a parent; (c) every final model has metadata whose invariants exist in CATALOG and whose key is in the registry exactly once.

## Example: closed-form SDOF test
```python
import jax.numpy as jnp
import pytest
from eqhazard.im.sdof import sdof_response
from eqhazard.testing.motions import harmonic_motion
from eqhazard.testing.tolerances import assert_roundoff


@pytest.mark.verification
@pytest.mark.parametrize("period", [0.2, 1.0, 3.0])
def test_nigam_jennings_harmonic_steady_state(period):
    """Nigam-Jennings recurrence (1969) reproduces the closed-form steady-state amplitude of a damped SDOF."""
    motion, _ = harmonic_motion(freq_hz=2.0, amplitude=1.0, dt=0.005, duration=40.0)
    resp = sdof_response(motion, periods=jnp.array([period]), damping=0.05)
    wn, w, z = 2 * jnp.pi / period, 2 * jnp.pi * 2.0, 0.05
    amp = 1.0 / jnp.sqrt((wn**2 - w**2) ** 2 + (2 * z * wn * w) ** 2)
    defect = float(jnp.max(jnp.abs(resp.disp[-2000:])) - amp)
    assert_roundoff(defect, scale=float(amp), n_ops=8000, dtype=resp.disp.dtype, label=f"sdof_T{period}")
```
The recurrence coefficients are derived in the test (gates.md rule 1), never read from a stored number.

## Example: Taylor test over the registry
```python
import jax
import jax.numpy as jnp
import pytest
from eqhazard.registry import select
from eqhazard.testing.tolerances import assert_taylor_slopes


@pytest.mark.ad
@pytest.mark.parametrize("entry", select(ad_mode="vjp"), ids=lambda e: e.metadata.key)
def test_taylor_remainder(entry):
    """Reverse-mode gradient of a GMM mean is consistent: remainder slopes 1 and 2, away from declared kinks."""
    case = entry.smoke_case()
    J, x0 = case.objective, case.state0
    leaves, tdef = jax.tree.flatten(x0)
    keys = jax.random.split(jax.random.key(0), len(leaves))
    dx = jax.tree.unflatten(tdef, [jax.random.normal(k, a.shape, a.dtype) for k, a in zip(keys, leaves)])
    dJ = sum(jnp.vdot(g, d) for g, d in zip(jax.tree.leaves(jax.grad(J)(x0)), jax.tree.leaves(dx)))
    hs = [1e-2 / 2**k for k in range(5)]
    J0 = J(x0)
    r0, r1 = [], []
    for h in hs:
        Jh = J(jax.tree.map(lambda a, b: a + h * b, x0, dx))
        r0.append(float(jnp.abs(Jh - J0)))
        r1.append(float(jnp.abs(Jh - J0 - h * dJ)))
    assert_taylor_slopes(hs, r0, r1, scale=float(jnp.abs(J0)), label=entry.metadata.key)
```

## Example: validation against the registry
```python
import pytest
from eqhazard.testing.provenance import reference
from eqhazard.testing.tolerances import assert_within_band


@pytest.mark.validation
def test_peer_psha_set1_case1():
    """Hazard rate of PEER PSHA Set 1 Case 1 (Thomas, Wong and Abrahamson, PEER 2010/106) inside the published band."""
    ref = reference("thomas2010_peer_psha.set1_case1")
    rate = hazard_rate_at(ref.im_level)  # computed by the library under test
    assert_within_band(rate, ref=ref.value, band=ref.band, label=ref.key, band_kind=ref.band_kind)
```

The case definition (source geometry, magnitude bins, GMM parameters) also comes from the registry, not from literals. While the key is UNVERIFIED, `reference()` raises and the criterion is reference-blocked (gates.md rule 3).

## Additions for eq-hazard
- Statistical checks on stochastic ensembles use `assert_statistical` (|mean - target| <= 5 SE, fixed keys, n logged) with n stated in the design doc.
- Coverage-of-credible-interval checks are binomial: observed coverage within 5 binomial SE of nominal over at least 200 replicates.
- Oracle comparisons log every difference with magnitude; differences above the round-off bound must be explained in `docs/decisions/references.md` with the test that confirmed the explanation (gates.md rule 4).

## Rules
- No skip/xfail; environment tests use markers (gpu, oracle, network, slow, licensed_data).
- Hypothesis "ci" profile; max_examples never below 200.
- Coverage: branch coverage >= 85% overall, >= 95% for core, testing, motion, im.
- Mutation testing weekly (mutmut) on the SDOF recurrence, hazard integration, distance metrics and tolerance helpers; surviving mutants become new tests.
