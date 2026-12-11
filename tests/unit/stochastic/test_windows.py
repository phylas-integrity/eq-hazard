"""Unit tests of ``eqhazard.stochastic.windows`` (contract phase-08 E13; owner W4).

Reference key: none read. Window parameters are test design values (deliberately not Boore's published eps, eta and
f_Tgm). Every expected value is rebuilt here with NumPy from eqs (24) to (28) of Boore (2003) as quoted in the module
docstring: ``b = -eps ln(eta) / (1 + eps (ln(eps) - 1))``, ``c = b / eps``, ``a = (e / eps)^b``,
``w = a (t'/t_eta)^b exp(-c t'/t_eta)``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from eqhazard.stochastic._components import AbstractWindow
from eqhazard.stochastic.windows import BoxcarWindow, SaragoniHart
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

EPS, ETA, F_TGM, T_START = 0.25, 0.1, 1.8, 0.35  # test design parameters
T_GM = 6.0  # design duration [s]


def _abc(eps, eta):
    """Eqs (25) to (27) rebuilt with NumPy."""
    b = -eps * np.log(eta) / (1.0 + eps * (np.log(eps) - 1.0))
    return (np.e / eps) ** b, b, b / eps


def _sh(dtype=jnp.float64, eps=EPS, eta=ETA, f=F_TGM, t0=T_START):
    return SaragoniHart(*(jnp.asarray(v, dtype) for v in (eps, eta, f, t0)))


def test_unit_peak_at_eps_t_eta_and_eta_at_t_eta():
    """E13 derived properties: ``w(t_start + eps t_eta) = 1`` and ``w(t_start + t_eta) = eta`` (eqs 24 to 27).

    The two times are passed as grid points, so no interpolation enters. The constants ``(a, b, c)`` equal the NumPy
    rebuild of eqs (25) to (27). Mutant that must fail: ``c = b`` (instead of ``b / eps``) moves the peak away from
    ``eps t_eta`` and both values change by orders of magnitude.
    """
    w = _sh()
    t_eta = F_TGM * T_GM
    t = jnp.asarray([T_START + EPS * t_eta, T_START + t_eta])
    out = np.asarray(w(t, jnp.asarray(T_GM)))
    assert_roundoff(out[0] - 1.0, scale=1.0, n_ops=16, dtype=jnp.float64, label="E13 w(eps t_eta) = 1")
    assert_roundoff(out[1] - ETA, scale=ETA, n_ops=16, dtype=jnp.float64, label="E13 w(t_eta) = eta")
    got = np.array([float(v) for v in w.shape_constants()])
    assert_array_roundoff(got, np.array(_abc(EPS, ETA)), n_ops=8, dtype=jnp.float64, label="E13 (a, b, c)")


def test_full_grid_matches_numpy_rebuild_zero_before_onset_and_bounded_by_one():
    """E13 on a grid offset by half a sample: equals the NumPy rebuild of eq (24), 0 for ``t' <= 0``, max at most 1.

    The grid has 0.5 dt offset from ``t_start`` (so no sample sits on the onset). Mutant that must fail: evaluating
    ``(t / t_eta)`` instead of ``(t' / t_eta)`` (ignoring ``t_start``) changes every sample after the onset.
    """
    dt, n = 0.02, 1024
    t = (np.arange(n) + 0.5) * dt
    w = _sh()
    got = np.asarray(w(jnp.asarray(t), jnp.asarray(T_GM)))
    a, b, c = _abc(EPS, ETA)
    tp = t - T_START
    x = np.where(tp > 0, tp, 1.0) / (F_TGM * T_GM)
    want = np.where(tp > 0, a * x**b * np.exp(-c * x), 0.0)
    assert_array_roundoff(got, want, n_ops=16, dtype=jnp.float64, label="E13 full grid")
    assert np.all(got[tp <= 0] == 0.0)
    assert got.max() <= 1.0 + 1e-12
    assert_roundoff(
        got.max() - 1.0, scale=1.0, n_ops=1_000, dtype=jnp.float64, label="E13 grid max near 1 (dt resolution)"
    )


def test_boxcar_is_one_on_the_open_closed_interval_and_zero_elsewhere():
    """E13 boxcar hand case: samples in ``(t_start, t_start + f_Tgm T_gm]`` are 1, others 0."""
    box = BoxcarWindow(jnp.asarray(1.5), jnp.asarray(1.0))
    t = jnp.asarray([0.0, 0.5, 1.0, 1.25, 4.0, 7.0, 7.0 + 1e-9, 9.0])  # box is (1, 1 + 1.5 * 4] = (1, 7]
    out = np.asarray(box(t, jnp.asarray(4.0)))
    np.testing.assert_array_equal(out, np.array([0, 0, 0, 1, 1, 1, 0, 0], dtype=float))
    assert out.dtype == np.float64


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved_both_windows(dtype):
    """Both windows keep the grid dtype; Saragoni-Hart agrees with float64 at that dtype's round-off."""
    t = (jnp.arange(256, dtype=dtype) + 0.5) * jnp.asarray(0.03, dtype)
    out = _sh(dtype)(t, jnp.asarray(T_GM, dtype))
    box = BoxcarWindow(jnp.asarray(F_TGM, dtype), jnp.asarray(T_START, dtype))(t, jnp.asarray(T_GM, dtype))
    assert out.dtype == dtype
    assert box.dtype == dtype
    ref = _sh(jnp.float64)(t.astype(jnp.float64), jnp.asarray(T_GM))
    assert_array_roundoff(out, ref, n_ops=16, dtype=dtype, label=f"E13 {np.dtype(dtype)} vs float64")


def test_jit_equals_eager_and_vmap_over_duration_equals_loop():
    """``jit`` and ``vmap`` over ``T_gm`` reproduce eager calls at round-off (both windows are pytrees)."""
    t = (jnp.arange(300) + 0.5) * 0.02
    durs = jnp.asarray([2.0, 5.0, 11.0])
    for win in (_sh(), BoxcarWindow(jnp.asarray(F_TGM), jnp.asarray(T_START))):
        eager = jnp.stack([win(t, d) for d in durs])
        fast = jax.jit(jax.vmap(lambda d, win=win: win(t, d)))(durs)
        assert_array_roundoff(fast, eager, n_ops=16, dtype=jnp.float64, label=f"E13 jit+vmap {type(win).__name__}")
        assert isinstance(win, AbstractWindow)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"eps": 0.0}, "eps"),
        ({"eps": 1.0}, "eps"),
        ({"eta": 1.5}, "eta"),
        ({"eta": 0.0}, "eta"),
        ({"f": -1.0}, "f_tgm"),
    ],
)
def test_invalid_parameters_raise(kwargs, match):
    """Validity range: ``eps`` and ``eta`` outside (0, 1) and a non-positive ``f_tgm`` are ``ValueError``."""
    with pytest.raises(ValueError, match=match):
        _sh(**kwargs)
    with pytest.raises(ValueError, match="f_tgm"):
        BoxcarWindow(jnp.asarray(0.0), jnp.asarray(0.0))
    with pytest.raises(TypeCheckError):
        SaragoniHart(0.2, 0.05, 2.0, 0.0)  # plain floats are not arrays: refused by the jaxtyping check


def test_derivatives_in_duration_match_closed_form_and_stay_finite_before_onset():
    """AD: ``dw/dT_gm = w (c x - b) / T_gm`` (``x = t' / t_eta``, from ``ln w = ln a + b ln x - c x``) at round-off.

    ``jax.grad`` is also finite (no NaN from the safe ``where``) on a grid containing samples before the onset, and
    zero there. ``jvp`` equals ``vjp`` (the same scalar through both modes). Mutant that must fail: dropping the
    ``jnp.where(on, tp / t_eta, 1.0)`` guard makes the gradient at ``t' <= 0`` NaN.
    """
    t = (jnp.arange(200) + 0.5) * 0.05
    w = _sh()
    g = jax.jacfwd(lambda d: w(t, d))(jnp.asarray(T_GM))
    a, b, c = _abc(EPS, ETA)
    tp = np.asarray(t) - T_START
    x = np.where(tp > 0, tp, 1.0) / (F_TGM * T_GM)
    wv = np.where(tp > 0, a * x**b * np.exp(-c * x), 0.0)
    want = np.where(tp > 0, wv * (c * x - b) / T_GM, 0.0)
    assert np.all(np.isfinite(np.asarray(g)))
    assert_array_roundoff(g, want, n_ops=16, dtype=jnp.float64, label="E13 dw/dT_gm")
    ct = jnp.linspace(0.3, 1.0, 200)
    vjp_val = jax.vjp(lambda d: w(t, d), jnp.asarray(T_GM))[1](ct)[0]
    jvp_val = jnp.vdot(ct, jax.jvp(lambda d: w(t, d), (jnp.asarray(T_GM),), (jnp.asarray(1.0),))[1])
    assert_roundoff(
        float(vjp_val - jvp_val), scale=float(abs(vjp_val)), n_ops=400, dtype=jnp.float64, label="E13 jvp vs vjp"
    )
    gp = jax.grad(lambda e: jnp.sum(SaragoniHart(e, w.eta, w.f_tgm, w.t_start)(t, jnp.asarray(T_GM))))(w.eps)
    assert np.isfinite(float(gp))
