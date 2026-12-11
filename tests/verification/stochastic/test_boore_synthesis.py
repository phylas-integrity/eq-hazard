"""Twin of P08-C01: the Boore (2003) point-source synthesis against an independent NumPy rebuild (contract phase-08).

Reference key: none read. Every constant here is a TEST DESIGN value (a stand-in, not a published parameter set): the
Brune constant ``c_B`` is a design value, and the site amplification is the unit amplification times a smooth analytic
function. The same check functions are called by the gated file ``test_boore_fas.py`` with the registry values
(``boore2003_smsim.fc_constant`` and ``boore_joyner1997``); this file runs in the fast tier and exercises the whole
machinery now.

Equations rebuilt here in NumPy from the contract text (E-numbers) and Boore (2003, Pure Appl. Geophys. 160, 635 to
676), read from ``contracts/verify08/pdf/boore2003.txt``; the lines relied on:
    Eq. (1), p. 637: "Y(M0, R, f) = E(M0, f) P(R, f) G(f) I(f)"; ``I(f)`` is the ``(2 pi f)^2`` of an acceleration.
    Eq. (4): the omega-square corner ``f_0 = c_B beta_s (dsigma / M0)^(1/3)`` (beta in km/s, dsigma in bar, M0 in
    dyne cm); the value of ``c_B`` is NOT read here (design value), the gated file parses the printed token.
    Eqs. (5) to (7) and Table 2: ``E(M0, f) = C M0 S(f)``, ``C = <R_tp> V F / (4 pi rho_s beta_s^3 R0)``, with
    ``S = 1 / (1 + (f/f_0)^2)`` (one corner) or ``(1 - eps_s) / (1 + (f/f_a)^2) + eps_s / (1 + (f/f_b)^2)`` (two).
    Eq. (9): geometric spreading ``R0 / R`` up to the first hinge, then ``Z(R_j) (R_j / R)^p_j`` (continuous).
    Eq. (8) and Fig. 7: ``P_an = exp(-pi f R / (Q(f) c_Q))``; ``Q`` is two power-law lines joined by a line in
    (log f, log Q) between the transition frequencies.
    Eqs. (19), (20): ``D(f) = (1 + (f/f_max)^8)^(-1/2) exp(-pi kappa0 f)``.
    Saragoni and Hart window (eqs 25 to 28), E12 duration ``T_gm = c_s / f_c + slope R``, E13 window.
    Section "Simulations of Time Series", p. 652: window the noise, transform, divide by the square root of the mean
    square amplitude (E15), multiply by the target, transform back (E16).
Equations used by the tests themselves: E2 and E3 (Fourier convention, Parseval with one-sided weights), E14 to E18
(noise, normalization, synthesis, keys), E17 (unbiasedness theorem), E30 and E31 (standard error, precision guard).

Round-off tolerances from ``eqhazard.testing.tolerances`` only. Statistical tests: 4000 records, 24 log bands from 0.1
to 20 Hz, tolerance 5 SE and an E31 guard (delta 0.12 for the bands, 0.05 for the energy).
"""

import dataclasses
import functools
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eqhazard.core import units
from eqhazard.stochastic._config import record_key
from eqhazard.stochastic.boore_point import BooreParams, synthesize, synthesize_spectrum, target_fas
from eqhazard.stochastic.duration_model import BooreDuration
from eqhazard.stochastic.path import BoorePath, PiecewiseSpreading, ThreeSegmentQ
from eqhazard.stochastic.site_amp import DiminutionSite, TabulatedAmplification
from eqhazard.stochastic.source_spectrum import BruneSource, TwoCornerSource
from eqhazard.stochastic.spectral import Normalization, one_sided_weights, rfft_grid
from eqhazard.stochastic.windows import SaragoniHart
from eqhazard.testing.tolerances import assert_positive, assert_roundoff, assert_statistical, roundoff_atol

pytestmark = pytest.mark.verification

DTYPE = "float64"
DT = 0.005  # s, test design
N = 16384  # df = 0.0122 Hz
N_REC = 4000
CHUNK = 500
N_BANDS = 24
F_LO, F_HI = 0.1, 20.0
DELTA_BAND = 0.12  # E31 guard resolution (relative), bands
DELTA_ENERGY = 0.05  # E31 guard resolution (relative), energy
BASE_SEED = 20030101  # fixed base key of the ensembles


def _conv(fn, x: float, src: str, dst: str) -> float:
    """Apply a ``core.units`` conversion to a Python float."""
    return float(fn(jnp.asarray(x, jnp.float64), src, dst))


@dataclasses.dataclass(frozen=True)
class Design:
    """Test design parameters (SI unless stated), all concrete floats."""

    c_b: float  # Brune constant of eq (4) (design value here, registry value in the gated file)
    kind: str  # "brune" or "two_corner"
    amp_f: tuple[float, ...]  # amplification table nodes [Hz]
    amp_a: tuple[float, ...]  # amplification table values
    beta: float = 3600.0  # m/s
    rho: float = 2700.0  # kg/m^3
    r_tp: float = 0.55
    v: float = 0.7071
    f_s: float = 2.0  # free-surface factor F
    r0_km: float = 1.0
    dsigma: float = 5.0e6  # Pa
    f0_target: float = 0.44  # Hz, sets M0 with c_b
    f_a: float = 0.3  # two-corner design (f_a, f_b, eps_s)
    f_b: float = 2.5
    eps_s: float = 0.2
    c_s: float = 0.6
    slope: float = 0.05  # s / km
    r_km: float = 60.0
    hinge_km: float = 40.0
    p1: float = 0.6
    q1: float = 150.0
    s1: float = 0.2
    q2: float = 220.0
    s2: float = 0.6
    f_r1: float = 1.0
    f_r2: float = 1.0
    f_t1: float = 0.5
    f_t2: float = 3.0
    c_q: float = 3500.0  # m/s
    f_max: float = 15.0
    kappa0: float = 0.03
    w_eps: float = 0.2
    w_eta: float = 0.05
    w_ftgm: float = 2.0
    t_start: float = 2.0

    @property
    def m0(self) -> float:
        """Seismic moment [N m] giving ``f_0 = f0_target`` with ``c_b`` through eq (4)."""
        beta_kms = _conv(units.convert_velocity, self.beta, "m/s", "km/s")
        dsigma_bar = _conv(units.convert_stress, self.dsigma, "Pa", "bar")
        m0_dyne = dsigma_bar * (self.c_b * beta_kms / self.f0_target) ** 3
        return _conv(units.convert_moment, m0_dyne, "dyne*cm", "N*m")


def smooth_amplification(
    f_lo: float = 0.05, f_hi: float = 60.0, n: int = 41
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return (nodes, values) of the design amplification ``1 + 1.5 f / (f + 1)`` on ``n`` log-spaced nodes."""
    f = np.logspace(math.log10(f_lo), math.log10(f_hi), n)
    return tuple(float(x) for x in f), tuple(float(x) for x in 1.0 + 1.5 * f / (f + 1.0))


def twin_design(kind: str) -> Design:
    """Return the design of the fast-tier twin (design ``c_B``, analytic amplification)."""
    f, a = smooth_amplification()
    return Design(c_b=5.0e6, kind=kind, amp_f=f, amp_a=a)  # design c_B, deliberately not the paper's value


def build_params(d: Design) -> BooreParams:
    """Return the ``BooreParams`` of design ``d``."""
    c = lambda x: jnp.asarray(x, jnp.float64)  # noqa: E731
    common = (c(d.beta), c(d.rho), c(d.r_tp), c(d.v), c(d.f_s), c(d.r0_km))
    if d.kind == "brune":
        source = BruneSource(c(d.m0), c(d.dsigma), *common, c(d.c_b))
    else:
        source = TwoCornerSource(c(d.m0), c(d.f_a), c(d.f_b), c(d.eps_s), *common)
    path = BoorePath(
        PiecewiseSpreading(c([d.hinge_km]), c([d.p1]), c(d.r0_km)),
        ThreeSegmentQ(c(d.q1), c(d.s1), c(d.f_r1), c(d.q2), c(d.s2), c(d.f_r2), c(d.f_t1), c(d.f_t2), c(d.c_q)),
    )
    site = DiminutionSite(TabulatedAmplification(c(d.amp_f), c(d.amp_a)), c(d.kappa0), c(d.f_max))
    return BooreParams(
        source=source,
        path=path,
        site=site,
        duration=BooreDuration(c(d.c_s), c([0.0]), c([0.0]), c(d.slope)),
        window=SaragoniHart(c(d.w_eps), c(d.w_eta), c(d.w_ftgm), c(d.t_start)),
        r_km=c(d.r_km),
    )


def corner_np(d: Design) -> float:
    """Duration corner ``f_c``: ``f_0`` of eq (4) (one corner) or ``f_a`` (two)."""
    if d.kind == "two_corner":
        return d.f_a
    beta_kms = _conv(units.convert_velocity, d.beta, "m/s", "km/s")
    dsigma_bar = _conv(units.convert_stress, d.dsigma, "Pa", "bar")
    m0_dyne = _conv(units.convert_moment, d.m0, "N*m", "dyne*cm")
    return d.c_b * beta_kms * (dsigma_bar / m0_dyne) ** (1.0 / 3.0)


def source_np(d: Design, f: np.ndarray) -> np.ndarray:
    """Rebuild ``E_s(f) = C M0 S(f)`` (E7)."""
    c = d.r_tp * d.v * d.f_s / (4.0 * math.pi * d.rho * d.beta**3 * d.r0_km * 1.0e3)
    if d.kind == "brune":
        shape = 1.0 / (1.0 + (f / corner_np(d)) ** 2)
    else:
        shape = (1.0 - d.eps_s) / (1.0 + (f / d.f_a) ** 2) + d.eps_s / (1.0 + (f / d.f_b) ** 2)
    return c * d.m0 * shape


def spreading_np(d: Design) -> float:
    """Eq (9) with one hinge for ``R > R_1``: ``(R0 / R_1) (R_1 / R)^p``."""
    if d.r_km <= d.hinge_km:
        return d.r0_km / d.r_km
    return (d.r0_km / d.hinge_km) * (d.hinge_km / d.r_km) ** d.p1


def q_np(d: Design, f: np.ndarray) -> np.ndarray:
    """Fig. 7 construction: two power-law lines joined by a line in (ln f, ln Q) between the transition frequencies."""
    lf = np.log(f)
    l1, l2 = math.log(d.f_t1), math.log(d.f_t2)
    low = math.log(d.q1) + d.s1 * (lf - math.log(d.f_r1))
    high = math.log(d.q2) + d.s2 * (lf - math.log(d.f_r2))
    at1 = math.log(d.q1) + d.s1 * (l1 - math.log(d.f_r1))
    at2 = math.log(d.q2) + d.s2 * (l2 - math.log(d.f_r2))
    mid = np.interp(lf, [l1, l2], [at1, at2])
    return np.exp(np.where(lf <= l1, low, np.where(lf >= l2, high, mid)))


def site_np(d: Design, f: np.ndarray) -> np.ndarray:
    """``G = Amp(f) D_fmax(f) exp(-pi kappa0 f)`` (E10), amplification by ln-ln interpolation with end clamping."""
    amp = np.exp(np.interp(np.log(f), np.log(d.amp_f), np.log(d.amp_a)))
    return amp * (1.0 + (f / d.f_max) ** 8) ** -0.5 * np.exp(-math.pi * d.kappa0 * f)


def target_np(d: Design, f: np.ndarray) -> np.ndarray:
    """Rebuild ``A(f)`` (E11) for ``f > 0``; the DC value is 0."""
    out = np.zeros_like(f)
    g = f[1:]
    path = spreading_np(d) * np.exp(-math.pi * g * (d.r_km * 1.0e3) / (q_np(d, g) * d.c_q))
    out[1:] = (2.0 * math.pi * g) ** 2 * source_np(d, g) * path * site_np(d, g)
    return out


def exponent_x(d: Design, f: np.ndarray) -> np.ndarray:
    """``x = pi f R / (Q c_Q) + pi kappa0 f``: the exponent whose rounding is carried by ``exp(-x)``."""
    return math.pi * f * (d.r_km * 1.0e3) / (q_np(d, f) * d.c_q) + math.pi * d.kappa0 * f


def window_np(d: Design, t: np.ndarray) -> np.ndarray:
    """Rebuild E12 and E13 (Saragoni-Hart) on the grid ``t``."""
    t_gm = d.c_s / corner_np(d) + d.slope * d.r_km
    eps, eta = d.w_eps, d.w_eta
    b = -eps * math.log(eta) / (1.0 + eps * (math.log(eps) - 1.0))
    c = b / eps
    a = (math.e / eps) ** b
    tp = t - d.t_start
    x = np.where(tp > 0, tp / (d.w_ftgm * t_gm), 1.0)
    return np.where(tp > 0, a * x**b * np.exp(-c * x), 0.0)


# ---------------------------------------------------------------------------------------------------------
# Check functions (shared with the gated file)
# ---------------------------------------------------------------------------------------------------------
def check_target_matches_rebuild(d: Design) -> float:
    """Assert ``|A_lib - A_test| <= tol`` at every bin (round-off, n_ops = 64 + ceil(x_j)); return the worst ratio.

    Returns
    -------
    float
        ``max_j |defect_j| / tol_j`` (below 1 for a pass).
    """
    f = np.arange(N // 2 + 1) / (N * DT)
    a_lib = np.asarray(target_fas(build_params(d), rfft_grid(N, DT)))
    a_test = target_np(d, f)
    assert a_lib[0] == 0.0
    assert a_test[0] == 0.0
    defect = np.abs(a_lib - a_test)[1:]
    x = exponent_x(d, f[1:])
    tol = np.array([roundoff_atol(64 + math.ceil(xj), float(aj), DTYPE) for xj, aj in zip(x, a_test[1:], strict=True)])
    j = int(np.argmax(defect / tol))
    assert_roundoff(
        float(defect[j]),
        scale=float(a_test[1 + j]),
        n_ops=64 + math.ceil(float(x[j])),
        dtype=DTYPE,
        label=f"target FAS ({d.kind}) worst bin {j + 1} f={f[j + 1]:.4g} Hz",
    )  # the bin with the largest defect / tolerance ratio, so every bin passes if this one does
    return float(defect[j] / tol[j])


def _band_bins(f: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    edges = np.logspace(math.log10(F_LO), math.log10(F_HI), N_BANDS + 1)
    band = np.digitize(f, edges) - 1
    ks = np.flatnonzero((band >= 0) & (band < N_BANDS))
    return ks, [np.flatnonzero(band[ks] == b) for b in range(N_BANDS)]


@functools.lru_cache(maxsize=8)
def _ensemble(d: Design, normalization: Normalization) -> tuple[np.ndarray, np.ndarray]:
    """Return (band matrix ``Y`` of shape ``(N_REC, N_BANDS)``, energy ratios ``(N_REC,)``) for ``d``.

    ``Y_rb`` is the mean over the bins of band ``b`` of ``|X_rk|^2 / A_test(f_k)^2`` with ``X = dt rfft(a)`` computed
    here; the energy ratio is ``dt sum a^2 / (df sum c_k A_test(f_k)^2)`` (E3, E17). Records in chunks of CHUNK.
    """
    params = build_params(d)
    f = np.arange(N // 2 + 1) / (N * DT)
    a_test = target_np(d, f)
    df = 1.0 / (N * DT)
    e_target = df * float(np.sum(np.asarray(one_sided_weights(N, jnp.float64)) * a_test**2))
    ks, groups = _band_bins(f)
    base = jax.random.key(BASE_SEED)

    @jax.jit
    def chunk(start):
        keys = jax.vmap(lambda r: record_key(base, r, 0))(start + jnp.arange(CHUNK))
        return synthesize(params, keys, capacity=N, dt=DT, normalization=normalization)

    y = np.empty((N_REC, N_BANDS))
    e = np.empty(N_REC)
    for i in range(N_REC // CHUNK):
        a = np.asarray(chunk(jnp.asarray(i * CHUNK)))
        x = np.fft.rfft(a, axis=1) * DT
        ratio = np.abs(x[:, ks]) ** 2 / a_test[ks] ** 2
        sl = slice(i * CHUNK, (i + 1) * CHUNK)
        for b, g in enumerate(groups):
            y[sl, b] = ratio[:, g].mean(axis=1)
        e[sl] = DT * np.sum(a**2, axis=1) / e_target
    return y, e


def check_band_power(d: Design, normalization: Normalization) -> None:
    """Assert the 24 band means of ``|X|^2 / A_test^2`` equal 1 within 5 SE, with the E31 guard (delta 0.12)."""
    y, _ = _ensemble(d, normalization)
    for b in range(N_BANDS):
        label = f"E17 band power {d.kind} {normalization} band {b}"
        assert_statistical(y[:, b], target=1.0, label=label)
        se = float(y[:, b].std(ddof=1) / math.sqrt(N_REC))
        assert_positive([DELTA_BAND * 1.0 - 5.0 * se], scale=1.0, label=f"E31 guard {label}")


def check_energy(d: Design, normalization: Normalization = "realization") -> None:
    """Assert ``E[dt sum a^2] = df sum c_k A_test^2`` within 5 SE (E3, E17), guard delta 0.05."""
    _, e = _ensemble(d, normalization)
    label = f"E17 energy {d.kind} {normalization}"
    assert_statistical(e, target=1.0, label=label)
    se = float(e.std(ddof=1) / math.sqrt(N_REC))
    assert_positive([DELTA_ENERGY * 1.0 - 5.0 * se], scale=1.0, label=f"E31 guard {label}")


def check_record_spectrum(d: Design, normalization: Normalization = "realization") -> None:
    """Assert the library spectrum equals ``A_test N~_test`` bin by bin and round-trips through the time series.

    (i) per bin ``|X_lib,k - A_k N~_k| <= tol`` with ``scale = A_k (|N~_k| + sum_n |nu_n| / sqrt(S))`` and
    ``n_ops = 4 N``, for 3 records; (ii) ``dt rfft(a) = X_lib`` by the FFT's own bound ``n_ops = 4 N``.
    """
    params = build_params(d)
    f = np.arange(N // 2 + 1) / (N * DT)
    a_test = target_np(d, f)
    w = window_np(d, np.arange(N) * DT)
    base = jax.random.key(BASE_SEED + 1)
    keys = jax.vmap(lambda r: record_key(base, r, 0))(jnp.arange(3))
    x_lib = np.asarray(synthesize_spectrum(params, keys, capacity=N, dt=DT, normalization=normalization))
    acc = np.asarray(synthesize(params, keys, capacity=N, dt=DT, normalization=normalization))
    for r in range(3):
        xi = np.asarray(jax.random.normal(record_key(base, r, 0), (N,), dtype=jnp.float64))
        nu = w * xi
        s = float(np.sum(nu**2)) if normalization == "realization" else float(np.sum(w**2))
        ntil = np.fft.rfft(nu) / math.sqrt(s)
        expect = a_test * ntil
        scale = a_test * (np.abs(ntil) + float(np.sum(np.abs(nu))) / math.sqrt(s))
        defect = np.abs(x_lib[r] - expect)
        tol = np.array([roundoff_atol(4 * N, float(sc), DTYPE) for sc in scale])
        j = int(np.argmax(defect / tol))
        assert_roundoff(
            float(defect[j]),
            scale=float(scale[j]),
            n_ops=4 * N,
            dtype=DTYPE,
            label=f"X = A N~ record {r} {normalization} worst bin {j}",
        )
        rt = np.fft.rfft(acc[r]) * DT
        assert_roundoff(
            float(np.max(np.abs(rt - x_lib[r]))),
            scale=float(np.max(np.abs(x_lib[r]))),
            n_ops=4 * N,
            dtype=DTYPE,
            label=f"round trip dt rfft(a) = X record {r}",
        )


def unbiasedness_defects(w: np.ndarray, mag: np.ndarray, s_rule: str = "full") -> tuple[float, float, float, float]:
    """Return (identity 1 defect, identity 2 defect, identity 3 defect, scale) over all ``2^N`` sign patterns.

    ``nu_n = w_n s_n |xi_n|``; ``V = fft(nu)`` (full set of bins); ``S = sum nu^2`` (E15, ``s_rule="full"``) or the
    one-sided mean ``(1 / N) sum_{k=0}^{N/2} |V_k|^2`` (``s_rule="one_sided"``, the mutant). Identity 1: the mean over
    patterns of ``|V_k|^2 / S`` is 1 for every k. Identity 2: the mean of ``|V_k|^2`` is ``sum w^2 |xi|^2``.
    Identity 3: ``sum_k |V_k|^2 = N S`` for every pattern.
    """
    n = w.size
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    nu = signs * (w * mag)
    v = np.fft.fft(nu, axis=1)
    p = np.abs(v) ** 2
    s = np.sum(nu**2, axis=1) if s_rule == "full" else np.sum(p[:, : n // 2 + 1], axis=1) / n
    d1 = float(np.max(np.abs(np.mean(p / s[:, None], axis=0) - 1.0)))
    target2 = float(np.sum((w * mag) ** 2))
    d2 = float(np.max(np.abs(np.mean(p, axis=0) - target2)))
    d3 = float(np.max(np.abs(np.sum(p, axis=1) - n * np.sum(nu**2, axis=1))))
    return d1, d2, d3, max(target2, 1.0)


# ---------------------------------------------------------------------------------------------------------
# Twin tests (design parameters, fast tier)
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["brune", "two_corner"])
def test_target_fas_matches_independent_rebuild(kind):
    """E6 to E11: ``target_fas`` equals the NumPy rebuild at every bin to round-off (the worst ratio is logged)."""
    ratio = check_target_matches_rebuild(twin_design(kind))
    print(f"target FAS {kind}: worst defect / tolerance = {ratio:.3g}")
    assert ratio <= 1.0


@pytest.mark.parametrize("normalization", ["realization", "expected"])
def test_ensemble_band_power_matches_target(normalization):
    """E17: 24 band means of ``|X|^2 / A_test^2`` over 4000 records are 1 within 5 SE (Brune design)."""
    check_band_power(twin_design("brune"), normalization)


def test_ensemble_band_power_matches_target_two_corner():
    """E17 for the two-corner source (realization normalization)."""
    check_band_power(twin_design("two_corner"), "realization")


def test_ensemble_energy_matches_target():
    """E3 and E17: ``E[dt sum a^2] = df sum_k c_k A_k^2`` within 5 SE (realization), guard 0.05."""
    check_energy(twin_design("brune"))


@pytest.mark.parametrize("kind", ["brune", "two_corner"])
def test_record_spectrum_equals_target_times_noise(kind):
    """E14 to E16: the library spectrum equals ``A_test N~_test`` per bin, and ``dt rfft(a)`` equals it (round trip)."""
    check_record_spectrum(twin_design(kind))


def test_record_spectrum_expected_normalization():
    """E15 with ``S = sum w^2``: same identity for the deterministic normalization."""
    check_record_spectrum(twin_design("brune"), "expected")


@given(mag=st.lists(st.floats(min_value=0.1, max_value=5.0), min_size=8, max_size=8))
def test_unbiasedness_theorem_exact(mag):
    """E17 without sampling error: ``N = 8``, a fixed window, all ``2^8`` sign patterns of ``xi``.

    Identity 1 (``mean |V_k|^2 / S = 1`` for every k), identity 2 (``mean |V_k|^2 = sum w^2 |xi|^2``), identity 3
    (``sum_k |V_k|^2 = N S``), each by ``assert_roundoff`` with ``n_ops = 4 * 2^8`` (and ``4 N`` for identity 3).
    """
    w = np.array([0.0, 0.3, 1.0, 0.8, 0.5, 0.2, 0.1, 0.0])  # fixed design window with zeros (S > 0 a.s.)
    d1, d2, d3, scale = unbiasedness_defects(w, np.asarray(mag))
    assert_roundoff(d1, scale=1.0, n_ops=4 * 2**8, dtype=DTYPE, label="E17 identity 1 mean |V|^2 / S = 1")
    assert_roundoff(d2, scale=scale, n_ops=4 * 2**8, dtype=DTYPE, label="E17 identity 2 mean |V|^2 = sum w^2 xi^2")
    assert_roundoff(d3, scale=scale * 8, n_ops=4 * 8, dtype=DTYPE, label="E3 identity 3 sum |V|^2 = N S")
