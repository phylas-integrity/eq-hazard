"""P08-C08: automatic differentiation of the Boore point-source synthesis at fixed keys (contract phase-08, 4 C08).

Reference key: none read. ``c_B`` and every other value are test design values (the ``Design`` of the twin module
``tests/verification/stochastic/test_boore_synthesis.py`` with ``c_B = 5e6``, a design constant, R10); the Taylor test
needs no published constant because ``pi / (2 g_n)`` in the Arias intensity does not change a Taylor test.

Equations: E11 target spectrum, E13 window, E14 to E16 synthesis, E3 Parseval with one-sided weights, E18 keys (fixed
base key, 64 records, one chunk). Objectives at fixed keys (64 records, ``dt`` 0.005 s, ``N`` 8192, Saragoni-Hart
window, realization normalization):
    ``J_E = mean_r ln(dt sum_n a_rn^2)`` (proportional to ln Arias intensity),
    ``J_F = mean_r ln(mean over 1 to 5 Hz of |X_rk|^2)``.
Parameters: the stress drop ``dsigma`` (through ``f_0`` hence ``T_gm`` and the window) and ``kappa0``.
The kappa0 identity: kappa0 does not enter the window, so by E3 and E16
``d/dkappa0 (dt sum a^2) = df sum_k c_k (-2 pi f_k) A_k^2 |N~_k|^2`` exactly at fixed keys.
The PSA Taylor test (``test_taylor_psa_fixed_argmax``) waits for Phase 02 IR-1 and is a handoff from W9; not here.
"""

import importlib.util
import math
import pathlib
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.stochastic import spectral
from eqhazard.stochastic._config import record_key
from eqhazard.stochastic.boore_point import BooreParams, synthesize, synthesize_spectrum
from eqhazard.testing.tolerances import assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

_TWIN = pathlib.Path(__file__).resolve().parents[1] / "verification" / "stochastic" / "test_boore_synthesis.py"
_spec = importlib.util.spec_from_file_location("_boore_twin_ad", _TWIN)
assert _spec is not None
assert _spec.loader is not None
twin = importlib.util.module_from_spec(_spec)
sys.modules["_boore_twin_ad"] = twin
_spec.loader.exec_module(twin)

DT = 0.005
N = 8192
N_REC = 64
DTYPE = "float64"
BAND = (1.0, 5.0)
DESIGN = twin.twin_design("brune")
BASE_PARAMS = twin.build_params(DESIGN)  # concrete, built outside any transformation
BASE = jax.random.key(20081211)
KEYS = jax.vmap(lambda r: record_key(BASE, r, 0))(jnp.arange(N_REC))
F_GRID = np.arange(N // 2 + 1) / (N * DT)
BAND_BINS = np.flatnonzero((BAND[0] <= F_GRID) & (BAND[1] >= F_GRID))


def _params(theta: jax.Array, which: str) -> BooreParams:
    p = BASE_PARAMS
    if which == "dsigma":
        return eqx.tree_at(lambda q: q.source.stress, p, theta)
    return eqx.tree_at(lambda q: q.site.kappa0, p, theta)


def _j_energy(theta: jax.Array, which: str) -> jax.Array:
    a = synthesize(_params(theta, which), KEYS, capacity=N, dt=DT, normalization="realization")
    return jnp.mean(jnp.log(DT * jnp.sum(a**2, axis=1)))


def _j_band(theta: jax.Array, which: str) -> jax.Array:
    x = synthesize_spectrum(_params(theta, which), KEYS, capacity=N, dt=DT, normalization="realization")
    return jnp.mean(jnp.log(jnp.mean(jnp.abs(x[:, BAND_BINS]) ** 2, axis=1)))


_OBJECTIVES = {"J_E": _j_energy, "J_F": _j_band}
_THETA0 = {"dsigma": DESIGN.dsigma, "kappa0": DESIGN.kappa0}


@pytest.mark.parametrize("objective", ["J_E", "J_F"])
@pytest.mark.parametrize("which", ["dsigma", "kappa0"])
def test_taylor_energy_and_band_fas(which, objective):
    """Taylor slopes (zeroth order 1, first order 2) of the objective along ``h = 1e-2 theta / 2^j``, j = 0 to 4."""
    fn = jax.jit(lambda th: _OBJECTIVES[objective](th, which))
    theta = jnp.asarray(_THETA0[which], jnp.float64)
    j0 = float(fn(theta))
    g = float(jax.grad(fn)(theta))
    hs = [1.0e-2 * float(theta) / 2**j for j in range(5)]
    vals = [float(fn(theta + h)) for h in hs]
    r0 = [abs(v - j0) for v in vals]
    r1 = [abs(v - j0 - h * g) for v, h in zip(vals, hs, strict=True)]
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), label=f"Taylor {objective} in {which}")


def _noise_spectra(window: np.ndarray) -> np.ndarray:
    """Rebuild ``N~_k`` of E14 and E15 (realization) for the fixed keys, per record, with the test's own window."""
    out = np.empty((N_REC, N // 2 + 1), complex)
    for r in range(N_REC):
        xi = np.asarray(jax.random.normal(record_key(BASE, r, 0), (N,), dtype=jnp.float64))
        nu = window * xi
        out[r] = np.fft.rfft(nu) / math.sqrt(float(np.sum(nu**2)))
    return out


def _kappa_closed_form() -> tuple[float, float]:
    """Return ``(closed-form derivative, scale)`` of ``mean_r dt sum a^2`` with respect to kappa0 (E3, E16)."""
    window = twin.window_np(DESIGN, np.arange(N) * DT)
    a_test = twin.target_np(DESIGN, F_GRID)
    ntil = _noise_spectra(window)
    df = 1.0 / (N * DT)
    c = np.full(N // 2 + 1, 2.0)
    c[0] = c[-1] = 1.0
    terms = df * np.sum(c * (2.0 * math.pi * F_GRID) * a_test**2 * np.abs(ntil) ** 2, axis=1)
    return -float(np.mean(terms)), float(np.mean(terms))


def _check_kappa_gradient() -> tuple[float, float]:
    """Assert ``jax.grad`` of the energy (time domain and through ``energy_from_spectrum``) equals the closed form."""
    exact, scale = _kappa_closed_form()
    theta = jnp.asarray(DESIGN.kappa0, jnp.float64)

    def e_time(k):
        a = synthesize(_params(k, "kappa0"), KEYS, capacity=N, dt=DT, normalization="realization")
        return jnp.mean(DT * jnp.sum(a**2, axis=1))

    def e_spec(k):
        x = synthesize_spectrum(_params(k, "kappa0"), KEYS, capacity=N, dt=DT, normalization="realization")
        return jnp.mean(spectral.energy_from_spectrum(x, N, DT))

    g_time, g_spec = float(jax.grad(e_time)(theta)), float(jax.grad(e_spec)(theta))
    for name, g in (("time domain", g_time), ("energy_from_spectrum", g_spec)):
        assert_roundoff(
            g - exact, scale=scale, n_ops=2 * N + 64, dtype=DTYPE, label=f"d/dkappa0 dt sum a^2 closed form, {name}"
        )
    return g_spec / exact, scale


def test_kappa_gradient_matches_closed_form():
    """E3 and E16: the kappa0 derivative of the energy equals ``df sum c_k (-2 pi f_k) A_k^2 |N~_k|^2`` at round-off."""
    ratio, _ = _check_kappa_gradient()
    print(f"gradient / closed form = {ratio:.15g}")


def test_jvp_vjp_agree():
    """Adjoint identity ``<jvp(v), w> = <v, vjp(w)>`` for random ``v``, ``w`` over every inexact leaf of the params."""
    n, n_rec = 1024, 4
    keys = KEYS[:n_rec]
    params = twin.build_params(DESIGN)
    dyn, static = eqx.partition(params, eqx.is_inexact_array)

    def f(d):
        return synthesize(eqx.combine(d, static), keys, capacity=n, dt=DT, normalization="realization")

    leaves, treedef = jax.tree_util.tree_flatten(dyn)
    rng = np.random.default_rng(int(jax.random.key_data(BASE)[-1]))  # seed derived from the fixed key
    v = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(rng.standard_normal(np.shape(x))) for x in leaves])
    out, jv = jax.jvp(f, (dyn,), (v,))
    w = jnp.asarray(rng.standard_normal(out.shape))
    _, pullback = jax.vjp(f, dyn)
    (vw,) = pullback(w)
    lhs = float(jnp.vdot(jv, w))
    rhs = float(
        sum(jnp.vdot(a, b) for a, b in zip(jax.tree_util.tree_leaves(v), jax.tree_util.tree_leaves(vw), strict=True))
    )
    print(f"<jvp v, w> = {lhs:.6e}, <v, vjp w> = {rhs:.6e}, {len(leaves)} leaves")
    assert_roundoff(lhs - rhs, scale=abs(lhs) + abs(rhs), n_ops=4 * n, dtype=DTYPE, label="jvp / vjp adjoint identity")
