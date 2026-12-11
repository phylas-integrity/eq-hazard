"""P08-C09: large-ensemble FAS and Sa statistics of the Boore point-source generator (GPU, deferred; contract phase-08).

Never executed in this project (DECISIONS-08 D6): the file is marked ``verification`` and ``gpu`` so every local and CI
selector (``not gpu``) skips it; the conductor queues it in ``scripts/vast/queue.txt``. It must only collect under
``pytest --collect-only -m gpu``.

Equations relied on (contract phase-08 section 1; each is a design rule of the contract, checked here in NumPy)
    E2, E3: ``X_k = dt sum_n a_n exp(-2 pi i k n / N)``, ``FAS(f_k) = |X_k|`` (two-sided modulus, not doubled),
    ``dt sum a_n^2 = df sum_{k=0}^{N/2} c_k |X_k|^2`` with ``c_0 = c_{N/2} = 1`` and ``c_k = 2`` otherwise.
    E17 (unbiasedness theorem): ``E|N~_k|^2 = 1`` exactly for every bin ``k`` and both normalizations, hence
    ``E[|X_k|^2 / A_k^2] = 1`` and ``E[dt sum a^2] = df sum_k c_k A_k^2``. So the targets below are exact and carry no
    model error: any deviation beyond 5 standard errors is a defect of the generator or of the test.
    E30, E31: ``assert_statistical`` (5 SE of the sample mean) and the precision guard ``delta |mu| - 5 SE > 0``
    (relative form, targets are 1) or ``delta_abs - 5 SE > 0`` (absolute form, ln PSA target is unbounded away from 0).
Source reading (step 0; Boore, D. M. 2003, Pure Appl. Geophys. 160, read from ``contracts/verify08/pdf/boore2003.txt``)
    p. 656, on the mean spectrum of an ensemble: "it is only the mean of the individual spectra for a number of
    simulations that will match the target spectrum. An example of this is shown in Figure 18, in which the mean of
    the spectra from 640 realizations is almost indistinguishable from the target spectrum".
    The model equations rebuilt in NumPy below (eqs (4) to (10), (19), (20) of the same paper) are those of the
    contract's E6 to E11; every input here is a TEST DESIGN VALUE (``c_B`` included), not a published parameter set,
    so the file reads no registry key (criterion key list empty).
What this file adds to P08-C01
    The same band and energy checks at ``n = 10^5`` (guard ``delta = 0.03``), and the confirmation that the CPU-scale
    ln PSA mean (4000 records, independent base key) agrees within 5 SE with the large-ensemble mean of ln PSA
    (``10^5`` records). The target's own SE is ``sqrt(4000 / 10^5) = 0.2`` times the sample's, which inflates the
    effective z by at most ``sqrt(1.04) = 1.02`` (stated so the test cannot fail for that reason).
Mutants (listed, not committed): the one-sided/two-sided power mix-up (ratio 2 or 0.5 in |X|^2) fails every band;
``dt`` dropped in E2 fails the energy test by orders of magnitude.
"""

import functools
import math
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.im.response_spectrum import response_spectrum
from eqhazard.stochastic.boore_point import BooreParams, BoorePointSimulator
from eqhazard.stochastic.duration_model import BooreDuration
from eqhazard.stochastic.path import BoorePath, PiecewiseSpreading, ThreeSegmentQ
from eqhazard.stochastic.site_amp import DiminutionSite, TabulatedAmplification
from eqhazard.stochastic.source_spectrum import BruneSource
from eqhazard.stochastic.spectral import Normalization
from eqhazard.stochastic.windows import SaragoniHart
from eqhazard.testing.tolerances import N_SIGMA, assert_positive, assert_statistical

pytestmark = [pytest.mark.verification, pytest.mark.gpu]

# ---- design values (test parameters, deliberately not a published set) ----
DT = 0.005  # s
CAPACITY = 16384  # N, df = 1 / (N dt) = 0.0122 Hz
N_LARGE = 100_000
N_CPU = 4000
CHUNK = 500  # records per jitted chunk program
BAND_EDGES_HZ = np.geomspace(0.1, 20.0, 25)  # 24 bands, log10(200) / 24 decades wide
PERIODS_S = (0.1, 0.2, 0.5, 1.0, 2.0)
DAMPING = 0.05
DELTA_FAS = 0.03  # relative resolution of the FAS and energy checks (contract section 4.0)
DELTA_LN_PSA = 0.05  # absolute resolution on ln PSA
K_LARGE_SEED = 90_001
K_CPU_SEED = 90_002
C_B_DESIGN = 5.0e6  # test design value of the eq (4) constant in Boore's units (km/s, bar, dyne cm)
CORNER_HZ = 0.44
STRESS_DROP_PA = 5.0e6
BETA_MS = 3600.0
RHO = 2700.0
R_KM = 60.0
HINGE_KM = 40.0
SPREAD_EXPONENT = 0.6
R0_KM = 1.0
RAD, PART, FREE = 0.55, 0.707, 2.0  # test values of <R_tp>, V, F
Q_LOW = (150.0, 0.2, 1.0)  # q1, s1, f_r1
Q_HIGH = (220.0, 0.6, 1.0)  # q2, s2, f_r2
Q_TRANSITION_HZ = (0.5, 3.0)
C_Q_MS = 3600.0
F_MAX_HZ = 15.0
KAPPA0_S = 0.03
C_S = 0.6
PATH_SLOPE = 0.05  # s per km
WINDOW = (0.25, 0.06, 2.0, 2.0)  # eps, eta, f_Tgm, t_start [s]
COMPONENTS = ("H1",)


def _analytic_amplification(f: np.ndarray) -> np.ndarray:
    """Smooth analytic test amplification (a bump near 2 Hz on 1), tabulated on log-spaced nodes."""
    return 1.0 + 0.5 * np.exp(-0.5 * (np.log(f / 2.0) / 0.8) ** 2)


_NODES_HZ = np.geomspace(0.05, 50.0, 61)
_NODES_AMP = _analytic_amplification(_NODES_HZ)


def _m0_newton_metre() -> float:
    """M0 [N m] giving the design corner frequency via eq (4): M0 = dsigma (c_B beta / f0)^3 in Boore's units."""
    beta_kms = float(units.convert_velocity(jnp.asarray(BETA_MS), "m/s", "km/s"))
    stress_bar = float(units.convert_stress(jnp.asarray(STRESS_DROP_PA), "Pa", "bar"))
    m0_dyne_cm = stress_bar * (C_B_DESIGN * beta_kms / CORNER_HZ) ** 3
    return float(units.convert_moment(jnp.asarray(m0_dyne_cm), "dyne*cm", "N*m"))


def _params() -> BooreParams:
    """Return the C01 twin configuration (Brune, one hinge, three-segment Q, f_max, kappa, Saragoni-Hart window)."""
    c = jnp.asarray
    source = BruneSource(
        c(_m0_newton_metre()), c(STRESS_DROP_PA), c(BETA_MS), c(RHO), c(RAD), c(PART), c(FREE), c(R0_KM), c(C_B_DESIGN)
    )
    path = BoorePath(
        PiecewiseSpreading(c([HINGE_KM]), c([SPREAD_EXPONENT]), c(R0_KM)),
        ThreeSegmentQ(
            c(Q_LOW[0]),
            c(Q_LOW[1]),
            c(Q_LOW[2]),
            c(Q_HIGH[0]),
            c(Q_HIGH[1]),
            c(Q_HIGH[2]),
            c(Q_TRANSITION_HZ[0]),
            c(Q_TRANSITION_HZ[1]),
            c(C_Q_MS),
        ),
    )
    site = DiminutionSite(TabulatedAmplification(c(_NODES_HZ), c(_NODES_AMP)), c(KAPPA0_S), c(F_MAX_HZ))
    return BooreParams(
        source=source,
        path=path,
        site=site,
        duration=BooreDuration(c(C_S), c([0.0]), c([0.0]), c(PATH_SLOPE)),
        window=SaragoniHart(*(c(v) for v in WINDOW)),
        r_km=c(R_KM),
    )


def _target_numpy(f: np.ndarray) -> np.ndarray:
    """Independent NumPy rebuild of the target FAS A(f) (E6 to E11), SI units, A(0) = 0.

    Written from the paper's equations (eq (4) corner, eq (5) to (7) source, eq (8), (9) path, Fig. 7 Q lines, eqs
    (10), (19), (20) site), never from the library's classes.
    """
    beta_kms = float(units.convert_velocity(jnp.asarray(BETA_MS), "m/s", "km/s"))
    stress_bar = float(units.convert_stress(jnp.asarray(STRESS_DROP_PA), "Pa", "bar"))
    m0_dyne = float(units.convert_moment(jnp.asarray(_m0_newton_metre()), "N*m", "dyne*cm"))
    km = float(units.convert_length(jnp.asarray(1.0), "km", "m"))
    f0 = C_B_DESIGN * beta_kms * (stress_bar / m0_dyne) ** (1.0 / 3.0)
    const = RAD * PART * FREE / (4.0 * math.pi * RHO * BETA_MS**3 * (R0_KM * km))
    e_s = const * _m0_newton_metre() / (1.0 + (f / f0) ** 2)
    z = R0_KM / R_KM if R_KM <= HINGE_KM else (R0_KM / HINGE_KM) * (HINGE_KM / R_KM) ** SPREAD_EXPONENT
    f_pos = np.where(f > 0, f, 1.0)
    f1, f2 = Q_TRANSITION_HZ
    q_lo = Q_LOW[0] * (f_pos / Q_LOW[2]) ** Q_LOW[1]
    q_hi = Q_HIGH[0] * (f_pos / Q_HIGH[2]) ** Q_HIGH[1]
    ln_q1 = math.log(Q_LOW[0] * (f1 / Q_LOW[2]) ** Q_LOW[1])
    ln_q2 = math.log(Q_HIGH[0] * (f2 / Q_HIGH[2]) ** Q_HIGH[1])
    mid = np.exp(ln_q1 + (ln_q2 - ln_q1) * np.log(f_pos / f1) / math.log(f2 / f1))
    q = np.where(f_pos <= f1, q_lo, np.where(f_pos >= f2, q_hi, mid))
    p_an = np.exp(-math.pi * f * (R_KM * km) / (q * C_Q_MS))
    amp = np.exp(np.interp(np.log(f_pos), np.log(_NODES_HZ), np.log(_NODES_AMP)))
    site = amp / np.sqrt(1.0 + (f / F_MAX_HZ) ** 8) * np.exp(-math.pi * KAPPA0_S * f)
    a = (2.0 * math.pi * f) ** 2 * e_s * z * p_an * site
    return np.where(f > 0, a, 0.0)


@functools.cache
def _ensemble(normalization: str, n: int, seed: int, want_psa: bool) -> dict[str, np.ndarray]:
    """Generate ``n`` records in chunks and return per-record band ratios, energy ratios and ln PSA.

    Returns
    -------
    dict
        ``"bands"`` (n, 24): mean over the bins of a band of ``|X_k|^2 / A_k^2``; ``"energy"`` (n,):
        ``dt sum a^2 / (df sum c_k A_k^2)``; ``"ln_psa"`` (n, period) when ``want_psa`` else absent.
    """
    params = _params()
    sim = BoorePointSimulator(
        dt=DT, components=COMPONENTS, normalization=cast(Normalization, normalization), chunk_size=CHUNK
    )
    df = 1.0 / (CAPACITY * DT)
    f = np.arange(CAPACITY // 2 + 1) * df
    a = _target_numpy(f)
    weights = np.full(f.shape, 2.0)
    weights[0] = weights[-1] = 1.0
    target_energy = df * float(np.sum(weights * a**2))
    starts = np.searchsorted(f, BAND_EDGES_HZ)
    base = jax.random.key(seed)
    periods = jnp.asarray(PERIODS_S)
    bands, energy, ln_psa = [], [], []
    for b in range(math.ceil(n / CHUNK)):
        m = min(CHUNK, n - b * CHUNK)
        motion = sim.simulate(params, jax.random.fold_in(base, b), n=m, capacity=CAPACITY)
        acc = np.asarray(motion.acc[:, 0, :])
        x = np.fft.rfft(acc, axis=-1) * DT
        ratio = np.abs(x[:, starts[0] : starts[-1]]) ** 2 / a[starts[0] : starts[-1]] ** 2
        sums = np.add.reduceat(ratio, starts[:-1] - starts[0], axis=-1)
        bands.append(sums / np.diff(starts))
        energy.append(DT * np.sum(acc**2, axis=-1) / target_energy)
        if want_psa:
            psa = response_spectrum(motion.acc, motion.n_valid, motion.dt, periods, jnp.asarray([DAMPING]), ("PSA",))
            ln_psa.append(np.log(np.asarray(psa[:, 0, 0, :, 0])))
    out = {"bands": np.concatenate(bands), "energy": np.concatenate(energy)}
    if want_psa:
        out["ln_psa"] = np.concatenate(ln_psa)
    return out


def _guard_relative(samples: np.ndarray, *, target: float, delta: float, label: str) -> None:
    """E31 relative form: ``delta |mu| - 5 SE > 0`` so the test could detect a relative defect ``delta``."""
    se = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
    assert_positive([delta * abs(target) - N_SIGMA * se], scale=abs(target), label=f"{label} precision guard")


def test_target_rebuild_is_nontrivial() -> None:
    """The NumPy target is positive on the band range and zero at DC (guards the rebuild against an all-zero target)."""
    f = np.arange(CAPACITY // 2 + 1) / (CAPACITY * DT)
    a = _target_numpy(f)
    assert a[0] == 0.0
    inside = a[(f >= BAND_EDGES_HZ[0]) & (f <= BAND_EDGES_HZ[-1])]
    assert np.all(np.isfinite(inside))
    assert np.all(inside > 0.0)


@pytest.mark.parametrize("normalization", ["realization", "expected"])
def test_large_ensemble_band_power(normalization: str) -> None:
    """E17 at ``n = 10^5``: the band mean of ``|X_k|^2 / A_k^2`` is 1 in each of the 24 bands (guard delta 0.03)."""
    bands = _ensemble(normalization, N_LARGE, K_LARGE_SEED, False)["bands"]
    for b in range(bands.shape[1]):
        label = f"C09 band {b} {normalization}"
        assert_statistical(bands[:, b], target=1.0, label=label)
        _guard_relative(bands[:, b], target=1.0, delta=DELTA_FAS, label=label)


@pytest.mark.parametrize("normalization", ["realization", "expected"])
def test_large_ensemble_energy(normalization: str) -> None:
    """E3 and E17 at ``n = 10^5``: ``dt sum a^2 / (df sum c_k A_k^2)`` has mean 1 (guard delta 0.03)."""
    energy = _ensemble(normalization, N_LARGE, K_LARGE_SEED, False)["energy"]
    label = f"C09 energy {normalization}"
    assert_statistical(energy, target=1.0, label=label)
    _guard_relative(energy, target=1.0, delta=DELTA_FAS, label=label)


@pytest.mark.parametrize("i_period", range(len(PERIODS_S)))
def test_cpu_scale_ln_psa_matches_large_ensemble(i_period: int) -> None:
    """The 4000-record ln PSA mean (key K_cpu) equals the 10^5-record mean (key K_large) within 5 SE; guard 0.05."""
    large = _ensemble("realization", N_LARGE, K_LARGE_SEED, True)["ln_psa"][:, i_period]
    cpu = _ensemble("realization", N_CPU, K_CPU_SEED, True)["ln_psa"][:, i_period]
    label = f"C09 ln PSA T={PERIODS_S[i_period]} s"
    assert_statistical(cpu, target=float(np.mean(large)), label=label)
    se = float(np.std(cpu, ddof=1) / math.sqrt(cpu.size))
    assert_positive([DELTA_LN_PSA - N_SIGMA * se], scale=DELTA_LN_PSA, label=f"{label} precision guard")
