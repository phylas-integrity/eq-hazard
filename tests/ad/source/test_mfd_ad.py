"""Differentiability of ``eqhazard.source.mfd`` (declared modes jvp and vjp; contract phase-04 sections 2.5 and 6).

No ``check_grads`` tolerances are used. Laws checked, each with its scale stated:

* the declared modes of every ``mfd`` registry entry are exactly ``{jvp, vjp}`` (no scan and no implicit solve, so
  ``vjp_checkpointed`` and ``vjp_implicit`` are not declared) and ``non_smooth`` is stated;
* Taylor slopes (``assert_taylor_slopes``) of the bin rates (vector output), of ``moment_per_event`` with an explicit
  ``gamma`` and of ``moment_rate`` (stubbed Hanks-Kanamori constants) in every array field, steps
  ``h = p_scale 2^-(k + 7)``, ``k = 0 .. 4``; every bin edge is at least ``20 h_max`` from the kinks ``m_min``, ``m_c``,
  ``m_max`` (asserted, the kinks move with ``m_max`` and ``delta_m2``); scale = the value; both ``jvp`` and the
  reverse-mode Jacobian give the same slopes. A quantity exactly linear in a field (the rates in ``total_rate``) must
  have a remainder at round-off; a quantity independent of a field must have derivative 0;
* the exprel branch: Taylor slopes in ``b`` at ``b = 1 / k`` (``beta = gamma``, the removable point of E13 and E14) and
  at ``b = (1 / k)(1 + 2^-20)`` inside the polynomial region;
* adjoint consistency ``<J v, w> = <v, J^T w>`` with scale ``||J v|| ||w|| + ||v|| ||J^T w||``, n_ops 64, and a 1
  percent wrong adjoint is shown to fail the same assertion.

Reference key: none read (the Hanks-Kanamori slope and offset are stubbed with test design values; explicit gamma
paths read nothing). All field values are test design parameters.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard import registry
from eqhazard.source import mfd as M
from eqhazard.testing import provenance as prov
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

STUB_K, STUB_C = 1.25, 4.5  # stubbed Hanks-Kanamori slope and offset: test design values, not the printed constants
GAMMA_EXPLICIT = 1.75  # explicit gamma of the key-free path (test design value)
CENTRES = np.array([4.9, 5.4, 5.9, 6.4, 6.9, 7.4])  # bin centres, width 0.5: edges 4.65, 5.15, ..., 7.65
WIDTH = 0.5
KS = range(5)

# (field names in order, base values, per-field step scale); the gradient is taken in all of them
FIELDS = {
    "source.mfd.truncated_gr": (
        ("b_value", "m_min", "m_max", "total_rate"),
        (0.9, 5.0, 7.4, 0.15),
        (0.5, 0.5, 0.5, 0.075),
    ),
    "source.mfd.youngs_coppersmith1985": (
        ("b_value", "m_min", "m_max", "total_rate", "delta_m1", "delta_m2"),
        (0.85, 5.0, 7.4, 0.15, 0.7, 0.9),
        (0.5, 0.5, 0.5, 0.075, 0.5, 0.5),
    ),
}


def _make(key: str, p: jnp.ndarray) -> M.TruncatedGR | M.YoungsCoppersmith1985:
    if key == "source.mfd.truncated_gr":
        return M.TruncatedGR(p[0], p[1], p[2], p[3], bin_width=WIDTH)
    return M.YoungsCoppersmith1985(p[0], p[1], p[2], p[3], p[4], p[5], bin_width=WIDTH)


def _quantities(key: str):
    """Return the three differentiable maps ``p -> vector`` of one MFD."""
    return {
        "rates": lambda p: _make(key, p).rates(jnp.asarray(CENTRES)),
        "moment_per_event": lambda p: jnp.atleast_1d(M.moment_per_event(_make(key, p), gamma=GAMMA_EXPLICIT)),
        "moment_rate": lambda p: jnp.atleast_1d(_make(key, p).moment_rate()),
    }


@pytest.fixture
def stubbed_hk(monkeypatch):
    """Stub the two Hanks-Kanamori registry leaves with test design values (the real keys are UNVERIFIED)."""

    def fake(name: str):
        value = {"hanks_kanamori1979.slope": STUB_K, "hanks_kanamori1979.offset": STUB_C}[name]
        return prov.Reference(name, value, 0.0, "defined", "", "stub", "stub", "stub")

    monkeypatch.setattr(prov, "reference", fake)


def _kinks(key: str, p: np.ndarray) -> list[float]:
    kinks = [float(p[1]), float(p[2])]
    if key.endswith("youngs_coppersmith1985"):
        kinks.append(float(p[2] - p[5]))
    return kinks


def _assert_margin(key: str, p0: np.ndarray, h_max: float, label: str) -> None:
    """Every bin edge is farther than 20 h_max from every kink (the kinks move by at most 20 h_max)."""
    edges = np.concatenate([CENTRES - WIDTH / 2, CENTRES + WIDTH / 2])
    gap = min(abs(e - k) for e in edges for k in _kinks(key, p0))
    assert gap > 20.0 * h_max, f"{label}: bin edge within 20 h_max of a kink (gap {gap})"


def test_declared_modes_are_exactly_jvp_and_vjp():
    """Both ``mfd`` entries declare {jvp, vjp} and state their non-smooth points; the other modes are not claimed."""
    entries = registry.select(family="mfd", ad_mode="vjp")
    assert {e.metadata.key for e in entries} == set(FIELDS)
    assert {e.metadata.key for e in registry.select(family="mfd", ad_mode="jvp")} == set(FIELDS)
    for e in entries:
        assert e.metadata.ad_modes == frozenset({"jvp", "vjp"})
        assert e.metadata.non_smooth
    assert registry.select(family="mfd", ad_mode="vjp_checkpointed", allow_empty=True) == ()
    assert registry.select(family="mfd", ad_mode="vjp_implicit", allow_empty=True) == ()


def _taylor_all(key, name, fn, p0, mode, extra_label=""):
    """Taylor slopes of every output component in every field; returns the count of pairs given the full test."""
    names, _, scales = FIELDS[key]
    f = jax.jit(fn)
    jvp = jax.jit(lambda p, v: jax.jvp(fn, (p,), (v,)))
    jac_rev = jax.jit(jax.jacrev(fn))(p0)
    n_taylor = 0
    for i, field in enumerate(names):
        h_max = scales[i] * 2.0 ** -(0 + 7)
        _assert_margin(key, np.asarray(p0), h_max, f"{name} wrt {field}")
        e = jnp.zeros(len(names)).at[i].set(1.0)
        f0, d_fwd = jvp(p0, e)
        deriv = d_fwd if mode == "jvp" else jac_rev[:, i]
        hs = [scales[i] * 2.0 ** -(k + 7) for k in KS]
        fh = np.stack([np.asarray(f(p0 + h * e)) for h in hs])
        for j in range(f0.shape[0]):
            if abs(float(f0[j])) == 0.0:
                continue  # an empty bin (rate exactly 0): nothing to differentiate
            r0 = np.abs(fh[:, j] - float(f0[j]))
            r1 = np.abs(fh[:, j] - float(f0[j]) - np.asarray(hs) * float(deriv[j]))
            label = f"{key} {name}[{j}] wrt {field} {mode}{extra_label}"
            if np.all(r0 == 0.0):  # independent of this field: derivative exactly 0
                assert float(deriv[j]) == 0.0, label
                continue
            if np.max(r1) <= 16 * np.finfo(np.float64).eps * abs(float(f0[j])):  # exactly linear in the field
                assert_roundoff(float(np.max(r1)), scale=abs(float(f0[j])), n_ops=16, dtype="float64", label=label)
                continue
            assert_taylor_slopes(hs, r0, r1, scale=abs(float(f0[j])), label=label)
            n_taylor += 1
    return n_taylor


@pytest.mark.parametrize("mode", ["jvp", "vjp"])
@pytest.mark.parametrize("quantity", ["rates", "moment_per_event", "moment_rate"])
@pytest.mark.parametrize("key", list(FIELDS))
def test_taylor_slopes_in_every_field(key, quantity, mode, stubbed_hk):
    """Taylor remainders of each quantity in each array field have slopes 1 and 2 (jvp), and vjp gives the same.

    ``r0 = |f(p + h e) - f(p)|`` and ``r1 = |f(p + h e) - f(p) - h f'(p)|`` with ``f'`` from forward mode or from the
    rows of the reverse-mode Jacobian; scale = ``|f(p)|``. The count of pairs that get the full Taylor test is
    asserted so the test cannot silently degrade.
    """
    names, base, _ = FIELDS[key]
    p0 = jnp.asarray(base)
    n_taylor = _taylor_all(key, quantity, _quantities(key)[quantity], p0, mode)
    expected_min = {"rates": 4 * (len(names) - 1), "moment_per_event": len(names) - 1, "moment_rate": len(names) - 1}
    assert n_taylor >= expected_min[quantity], f"{key} {quantity}: only {n_taylor} pairs got the full Taylor test"


@pytest.mark.parametrize("mode", ["jvp", "vjp"])
@pytest.mark.parametrize("factor", [1.0, 1.0 + 2.0**-20], ids=["at_beta_eq_gamma", "inside_polynomial_region"])
@pytest.mark.parametrize("key", list(FIELDS))
def test_taylor_slopes_in_b_on_the_exprel_branch(key, factor, mode, stubbed_hk):
    """Taylor slopes in ``b`` at ``beta = gamma`` (``b = 1 / k``) and ``2^-20`` away: the safe-exprel branch.

    The stubbed slope gives ``b0 = 1 / k``; ``(gamma - beta) X`` is 0 (or ``~ 2^-20``) so the polynomial branch of
    ``exprel`` is used at the base point, and the finite differences straddle into the quotient branch. Both
    ``moment_per_event`` and ``moment_rate`` (default gamma = ln(10) / k) are checked in ``b`` only.
    """
    names, base, _ = FIELDS[key]
    p0 = jnp.asarray(base).at[0].set(factor / STUB_K)
    for name in ("moment_per_event", "moment_rate"):
        fn = _quantities(key)[name]
        if name == "moment_per_event":
            gamma_fn = lambda p: jnp.atleast_1d(M.moment_per_event(_make(key, p)))  # noqa: E731  # default gamma = HK
            fn = gamma_fn
        f = jax.jit(fn)
        e = jnp.zeros(len(names)).at[0].set(1.0)
        f0, d_fwd = jax.jvp(fn, (p0,), (e,))
        deriv = d_fwd if mode == "jvp" else jax.jacrev(fn)(p0)[:, 0]
        hs = [2.0 ** -(k + 6) for k in KS]
        fh = np.array([float(f(p0 + h * e)[0]) for h in hs])
        r0, r1 = np.abs(fh - float(f0[0])), np.abs(fh - float(f0[0]) - np.asarray(hs) * float(deriv[0]))
        assert_taylor_slopes(
            hs, r0, r1, scale=abs(float(f0[0])), label=f"{key} {name} wrt b exprel branch {factor} {mode}"
        )


@pytest.mark.parametrize("key", list(FIELDS))
def test_jvp_vjp_adjoint_consistency(key, stubbed_hk):
    """``<J v, w> = <v, J^T w>`` at round-off for every quantity; a 1 percent wrong adjoint fails the assertion.

    Scale ``||J v|| ||w|| + ||v|| ||J^T w||``, n_ops 64; ``v`` and ``w`` from an explicit ``jax.random`` key.
    """
    names, base, _ = FIELDS[key]
    p0 = jnp.asarray(base)
    for name, fn in _quantities(key).items():
        k1, k2 = jax.random.split(jax.random.key(11))
        out = fn(p0)
        v, w = jax.random.normal(k1, (len(names),)), jax.random.normal(k2, out.shape)
        _, jv = jax.jvp(fn, (p0,), (v,))
        _, pull = jax.vjp(fn, p0)
        (jtw,) = pull(w)
        scale = float(jnp.linalg.norm(jv) * jnp.linalg.norm(w) + jnp.linalg.norm(v) * jnp.linalg.norm(jtw))
        defect = float(jnp.vdot(jv, w) - jnp.vdot(v, jtw))
        assert_roundoff(defect, scale=scale, n_ops=64, dtype=jv.dtype, label=f"adjoint {key} {name}")
        wrong = float(jnp.vdot(jv, w) - jnp.vdot(v, 1.01 * jtw))
        with pytest.raises(ToleranceError):
            assert_roundoff(wrong, scale=scale, n_ops=64, dtype=jv.dtype, label=f"adjoint mutant {key} {name}")
