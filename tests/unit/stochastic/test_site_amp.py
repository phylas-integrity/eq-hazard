"""Unit tests of ``eqhazard.stochastic.site_amp`` (contract phase-08 E10; owner W3).

Reference key: none read here. ``generic_rock_from_reference`` is exercised through a patched ``reference`` that
returns a table built in the test (a machinery check, not Boore and Joyner's values); the test that reads the real
``boore_joyner1997`` key is blocked until the key is VERIFIED and is not part of this file (contract section 3, D1).
Every number is a test design parameter (nodes, amplifications, kappa0, f_max), deliberately not a published set,
or a structural integer. Every expected quantity is rebuilt with plain Python or NumPy from the cited paper equation
(Boore 2003, eqs 10, 19, 20 and Fig. 11) and compared through ``eqhazard.testing.tolerances``.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.stochastic import site_amp as S
from eqhazard.stochastic._components import AbstractSite
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.unit

NODE_F = (0.1, 0.5, 2.0, 9.0, 40.0)  # Hz, test design parameters
NODE_A = (1.1, 1.5, 2.4, 3.1, 3.9)  # dimensionless, test design parameters


def _amp(dtype=jnp.float64, f=NODE_F, a=NODE_A) -> S.TabulatedAmplification:
    return S.TabulatedAmplification(freq=jnp.asarray(f, dtype), amp=jnp.asarray(a, dtype))


def _loglog(f: float, nf=NODE_F, na=NODE_A) -> float:
    """Amplification rebuilt by hand: straight between nodes in (ln f, ln A), constant beyond the end nodes."""
    if f <= nf[0]:
        return na[0]
    if f >= nf[-1]:
        return na[-1]
    for i in range(len(nf) - 1):
        if nf[i] <= f <= nf[i + 1]:
            w = math.log(f / nf[i]) / math.log(nf[i + 1] / nf[i])
            return math.exp(math.log(na[i]) + w * (math.log(na[i + 1]) - math.log(na[i])))
    raise AssertionError("unreachable")


F_GRID = (0.02, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 9.0, 20.0, 40.0, 80.0)


def test_amplification_matches_the_log_log_segments_and_is_constant_beyond_the_ends():
    """E10: linear in (ln f, ln A) between nodes (Fig. 11 plotted log-log), constant beyond the first and last node."""
    amp = _amp()
    got = np.asarray(amp(jnp.asarray(F_GRID)))
    expected = np.array([_loglog(f) for f in F_GRID])
    assert got.shape == (len(F_GRID),)
    assert_array_roundoff(got, expected, n_ops=24, dtype="float64", label="E10 amplification vs log-log rebuild")
    for f_out, want in ((1.0e-3, NODE_A[0]), (1.0e3, NODE_A[-1])):
        got_end = float(amp(jnp.asarray([f_out]))[0])
        assert_roundoff(got_end - want, scale=want, n_ops=8, dtype="float64", label=f"E10 constant beyond end, {f_out}")


def test_amplification_at_a_node_is_the_node_value_and_at_the_geometric_mean_is_the_geometric_mean():
    """E10 hand case: A(f_i) = A_i, and A(sqrt(f_i f_{i+1})) = sqrt(A_i A_{i+1}); a linear-in-f mutant misses it."""
    amp = _amp()
    at_nodes = np.asarray(amp(jnp.asarray(NODE_F)))
    assert_array_roundoff(at_nodes, np.asarray(NODE_A), n_ops=12, dtype="float64", label="E10 A at nodes")
    for i in range(len(NODE_F) - 1):
        fm = math.sqrt(NODE_F[i] * NODE_F[i + 1])
        want = math.sqrt(NODE_A[i] * NODE_A[i + 1])
        got = float(amp(jnp.asarray([fm]))[0])
        assert_roundoff(got - want, scale=want, n_ops=12, dtype="float64", label=f"E10 geometric midpoint, segment {i}")
        # mutant: straight in (f, A) at the same abscissa
        lin = NODE_A[i] + (NODE_A[i + 1] - NODE_A[i]) * (fm - NODE_F[i]) / (NODE_F[i + 1] - NODE_F[i])
        assert abs(lin - want) > 1.0e-3 * want


def test_amplification_at_zero_frequency_is_the_first_node_value_with_finite_gradients():
    """E10: f = 0 maps to the first node value (no log of 0); gradients in amp and in f stay finite."""
    amp = _amp()
    a0 = float(amp(jnp.zeros((1,)))[0])
    assert_roundoff(a0 - NODE_A[0], scale=NODE_A[0], n_ops=8, dtype="float64", label="E10 A(0) = A_1")
    g = jax.grad(lambda a: S.TabulatedAmplification(amp.freq, a)(jnp.zeros((1,)))[0])(amp.amp)
    assert_array_roundoff(
        np.asarray(g), np.array([1.0, 0.0, 0.0, 0.0, 0.0]), n_ops=8, dtype="float64", label="dA(0)/dA_i"
    )
    gf = jax.grad(lambda x: amp(x)[0])(jnp.zeros((1,)))
    assert np.all(np.isfinite(np.asarray(gf)))


def test_amplification_jit_vmap_batching_and_dtype():
    """Jit and eager agree; a batch of frequency vectors via vmap equals the rows; float32 stays float32."""
    amp = _amp()
    f = jnp.asarray([F_GRID[:5], F_GRID[5:10]])
    assert_array_roundoff(
        jax.jit(jax.vmap(amp))(f),
        jnp.stack([amp(row) for row in f]),
        n_ops=24,
        dtype="float64",
        label="jit+vmap vs rows",
    )
    out = _amp(jnp.float32)(jnp.asarray(F_GRID, jnp.float32))
    assert out.dtype == jnp.float32


@pytest.mark.parametrize(
    ("f", "a", "msg"),
    [
        ((0.5, 0.1, 2.0), (1.0, 1.2, 1.5), "increasing"),
        ((0.1, 0.1, 2.0), (1.0, 1.2, 1.5), "increasing"),
        ((0.0, 1.0, 2.0), (1.0, 1.2, 1.5), "positive"),
        ((0.1, 1.0, 2.0), (1.0, -1.2, 1.5), "positive"),
        ((0.1,), (1.0,), "at least two"),
    ],
)
def test_amplification_rejects_invalid_tables(f, a, msg):
    """Frequencies must be positive and strictly increasing, amplifications positive, at least two nodes."""
    with pytest.raises(ValueError, match=msg):
        _amp(f=f, a=a)


def test_unit_amplification_is_one_everywhere_in_the_requested_dtype():
    """``unit_amplification``: two nodes of amplification 1, so A(f) = 1 for every f >= 0 (tests, smoke cases)."""
    for name in ("float32", "float64"):
        dtype = jnp.dtype(name)
        u = S.unit_amplification(dtype)
        assert u.freq.shape == (2,)
        assert u.freq.dtype == dtype
        out = u(jnp.asarray([0.0, 0.01, 1.0, 55.0, 1.0e4], dtype))
        assert_array_roundoff(np.asarray(out), np.ones(5), n_ops=8, dtype=name, label=f"unit amplification {name}")


def test_amplification_gradients_closed_form_adjoint_and_taylor():
    """AD: at the geometric midpoint dA/dA_i = A / (2 A_i) for the two bracketing nodes; adjoint and Taylor slopes."""
    amp = _amp()
    fm = math.sqrt(NODE_F[1] * NODE_F[2])
    a = _loglog(fm)
    g = np.asarray(jax.grad(lambda v: S.TabulatedAmplification(amp.freq, v)(jnp.asarray([fm]))[0])(amp.amp))
    expected = np.array([0.0, a / (2.0 * NODE_A[1]), a / (2.0 * NODE_A[2]), 0.0, 0.0])
    assert_array_roundoff(g, expected, n_ops=24, dtype="float64", label="dA/dA_i at the geometric midpoint")
    fs = jnp.asarray([0.2, 0.7, 3.0, 15.0])
    w = jnp.asarray([0.5, -1.0, 2.0, 0.25])
    dv = jnp.asarray([0.3, -0.2, 0.5, 0.1, -0.4])

    def fun(v):
        return S.TabulatedAmplification(amp.freq, v)(fs)

    jv = jax.jvp(fun, (amp.amp,), (dv,))[1]
    vj = jax.vjp(fun, amp.amp)[1](w)[0]
    assert_roundoff(
        float(jnp.vdot(w, jv) - jnp.vdot(vj, dv)),
        scale=float(abs(jnp.vdot(w, jv))),
        n_ops=64,
        dtype="float64",
        label="adjoint <w, J dv> = <J^T w, dv>",
    )
    hs = [1.0e-2 / 2**k for k in range(6)]
    f0 = fun(amp.amp)
    r0 = [float(jnp.linalg.norm(fun(amp.amp + h * dv) - f0)) for h in hs]
    r1 = [float(jnp.linalg.norm(fun(amp.amp + h * dv) - f0 - h * jv)) for h in hs]
    assert_taylor_slopes(hs, r0, r1, scale=float(jnp.linalg.norm(f0)), label="Taylor A(f; amp)")


KAPPA0 = 0.035  # s, test design parameter
F_MAX = 12.0  # Hz, test design parameter


def _site(dtype=jnp.float64, kappa0=KAPPA0, f_max=F_MAX) -> S.DiminutionSite:
    return S.DiminutionSite(
        amplification=_amp(dtype),
        kappa0=jnp.asarray(kappa0, dtype),
        f_max=jnp.asarray(f_max, dtype),
    )


def _g_eq10(f: float, kappa0=KAPPA0, f_max=F_MAX) -> float:
    """Eq (10) with eqs (19), (20): G = A [1 + (f / f_max)^8]^(-1/2) exp(-pi kappa0 f); f_max = inf skips (19)."""
    d_fmax = 1.0 if math.isinf(f_max) else (1.0 + (f / f_max) ** 8) ** -0.5
    return _loglog(f) * d_fmax * math.exp(-math.pi * kappa0 * f)


def test_diminution_site_is_an_abstract_site_and_matches_eqs_10_19_20():
    """E10: ``G = A D`` with the fmax filter (eq 19, exponent 8, power -1/2) and the kappa0 filter (eq 20)."""
    site = _site()
    assert isinstance(site, AbstractSite)
    got = np.asarray(site(jnp.asarray(F_GRID)))
    expected = np.array([_g_eq10(f) for f in F_GRID])
    assert_array_roundoff(got, expected, n_ops=40, dtype="float64", label="E10 G(f) vs eqs (10), (19), (20)")
    # at f = f_max the fmax filter is exactly 2^(-1/2) (hand case), kappa0 = 0 isolates it
    at_corner = float(_site(kappa0=0.0)(jnp.asarray([F_MAX]))[0])
    want = _loglog(F_MAX) / math.sqrt(2.0)
    assert_roundoff(at_corner - want, scale=want, n_ops=24, dtype="float64", label="E10 D_fmax(f_max) = 2^-1/2")


def test_diminution_site_infinite_fmax_disables_eq19_and_zero_frequency_is_the_first_node():
    """E10: f_max = inf leaves A(f) exp(-pi kappa0 f); G(0) = A(f_1); a mutant with exponent 4 is detected."""
    site = _site(f_max=math.inf)
    got = np.asarray(site(jnp.asarray(F_GRID)))
    expected = np.array([_g_eq10(f, f_max=math.inf) for f in F_GRID])
    assert_array_roundoff(got, expected, n_ops=40, dtype="float64", label="E10 G(f), f_max = inf")
    g0 = float(site(jnp.zeros((1,)))[0])
    assert_roundoff(g0 - NODE_A[0], scale=NODE_A[0], n_ops=8, dtype="float64", label="E10 G(0) = A_1")
    f = 9.0
    mutant = _loglog(f) * (1.0 + (f / F_MAX) ** 4) ** -0.5 * math.exp(-math.pi * KAPPA0 * f)
    assert abs(float(_site()(jnp.asarray([f]))[0]) - mutant) > 1.0e-3 * mutant


def test_diminution_is_bounded_and_monotone():
    """Invariant: with A = 1 the site factor satisfies 0 < G <= 1 and does not increase with frequency."""
    site = S.DiminutionSite(S.unit_amplification(jnp.float64), jnp.asarray(KAPPA0), jnp.asarray(F_MAX))
    g = np.asarray(site(jnp.linspace(0.0, 60.0, 241)))
    assert g[0] == 1.0
    assert np.all(g > 0.0)
    assert np.all(g <= 1.0)
    assert np.all(np.diff(g) <= 0.0)


def test_diminution_site_jit_vmap_dtype():
    """Jit and eager agree, float32 stays float32."""
    site = _site()
    f = jnp.asarray(F_GRID)
    assert_array_roundoff(eqx.filter_jit(site)(f), site(f), n_ops=40, dtype="float64", label="jit vs eager")
    assert _site(jnp.float32)(f.astype(jnp.float32)).dtype == jnp.float32


@pytest.mark.parametrize("over", [{"kappa0": -0.01}, {"f_max": 0.0}, {"f_max": -3.0}])
def test_diminution_site_rejects_invalid_parameters(over):
    """kappa0 < 0 and non-positive f_max raise ValueError."""
    with pytest.raises(ValueError, match=r"kappa0|f_max"):
        _site(**over)


def test_diminution_site_gradients_finite_and_exact_including_infinite_fmax():
    """AD: dG/dkappa0 = -pi f G; dG/df_max matches the closed form; at f_max = inf it is 0, not NaN."""
    f = jnp.asarray([0.4, 3.0, 11.0, 20.0])

    def g_of(kappa0, f_max):
        return S.DiminutionSite(_amp(), kappa0, f_max)(f)

    k, fm = jnp.asarray(KAPPA0), jnp.asarray(F_MAX)
    base = np.asarray(g_of(k, fm))
    dk = np.asarray(jax.jacfwd(g_of, argnums=0)(k, fm))
    assert_array_roundoff(dk, -math.pi * np.asarray(f) * base, n_ops=40, dtype="float64", label="dG/dkappa0 = -pi f G")
    r = (np.asarray(f) / F_MAX) ** 8
    d_fm = np.asarray(jax.jacfwd(g_of, argnums=1)(k, fm))
    # d/df_max (1 + r)^(-1/2) with r = (f / f_max)^8: +4 r / (f_max (1 + r)) times D_fmax
    assert_array_roundoff(d_fm, base * 4.0 * r / (F_MAX * (1.0 + r)), n_ops=40, dtype="float64", label="dG/df_max")
    inf_grad = np.asarray(jax.jacrev(g_of, argnums=1)(k, jnp.asarray(math.inf)))
    assert np.all(np.isfinite(inf_grad))
    assert np.all(inf_grad == 0.0)
    hs = [1.0e-3 / 2**j for j in range(6)]
    f0 = np.linalg.norm(base)
    r0 = [float(np.linalg.norm(np.asarray(g_of(k + h, fm)) - base)) for h in hs]
    r1 = [float(np.linalg.norm(np.asarray(g_of(k + h, fm)) - base - h * dk)) for h in hs]
    assert_taylor_slopes(hs, r0, r1, scale=float(f0), label="Taylor G(f; kappa0)")


def test_generic_rock_from_reference_builds_the_amplification_from_the_registry_table(monkeypatch):
    """Machinery only: the registry table (n, 2) of (freq, amp) becomes the nodes; real values are not read here."""
    table = np.column_stack([np.asarray(NODE_F), np.asarray(NODE_A)])
    asked: list[str] = []

    class _Ref:
        value = table

    def fake_reference(key: str) -> _Ref:
        asked.append(key)
        return _Ref()

    monkeypatch.setattr("eqhazard.testing.provenance.reference", fake_reference)
    amp = S.generic_rock_from_reference()
    assert asked == ["boore_joyner1997.generic_rock"]
    np.testing.assert_array_equal(np.asarray(amp.freq), table[:, 0])
    np.testing.assert_array_equal(np.asarray(amp.amp), table[:, 1])
    _Ref.value = np.arange(6.0).reshape(2, 3)  # wrong column count
    with pytest.raises(ValueError, match="two columns"):
        S.generic_rock_from_reference()
