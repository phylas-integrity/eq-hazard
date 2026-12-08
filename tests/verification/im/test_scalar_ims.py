"""Exact values of PGA, PGV, PGD, Arias, CAV and significant duration on analytic fixtures (criterion P02-C06).

Laws: piecewise-linear integrals E11, Arias factor E12, Husid crossing E13 of the Phase 02 contract. The expected
values are derived here in closed form from E11 to E13 with ``testing.motions.exact_ims`` where it applies; no
quantity is read from the library. dt = 2^-7 s and the amplitudes 1.5 and -0.75 are dyadic, so every product in the
closed forms is exact in binary floating point. Reference keys: standard_gravity (VERIFIED, through
``core.units``); arias1970 and trifunac_brady1975 are UNVERIFIED and are used only by ``reference_blocked`` tests.
"""

import dataclasses
import math
import re

import jax.numpy as jnp
import numpy as np
import pytest
import sympy

from eqhazard.core.interfaces import Motion
from eqhazard.core.units import convert_dimensionless, standard_gravity
from eqhazard.im.duration import SignificantDuration, crossing_time, husid
from eqhazard.im.scalar import CAV, AriasIntensity, PeakMotion
from eqhazard.testing.motions import boxcar, exact_ims, impulse
from eqhazard.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.verification

DT = 2.0**-7  # s, dyadic design value
N = 512
I0 = 100  # impulse sample
S0, L = 64, 64  # boxcar start and length
AMPLITUDES = (1.5, -0.75)  # m/s^2, dyadic design values
_KW = {"periods": jnp.asarray([1.0]), "damping": 0.05}  # accepted and ignored by every scalar measure


def _impulse(a: float) -> Motion:
    return impulse(amplitude=a, dt=DT, n=N, index=I0)


def _boxcar(a: float) -> Motion:
    return boxcar(amplitude=a, dt=DT, n=N, start=S0, length=L)


def _pair(a: float, first: int, second: int) -> Motion:
    """Return +a at ``first`` and -a at ``second`` (impulse pair)."""
    other = impulse(amplitude=-a, dt=DT, n=N, index=second)
    m = impulse(amplitude=a, dt=DT, n=N, index=first)
    return dataclasses.replace(m, acc=m.acc + other.acc)


def _values(out) -> dict[str, float]:
    return {n.split(":")[0]: float(v) for n, v in zip(out.names, np.asarray(out.values), strict=True)}


@pytest.mark.parametrize("a", AMPLITUDES)
@pytest.mark.parametrize("fixture", ["impulse", "boxcar"])
def test_peak_motion_exact_on_fixtures(fixture, a):
    """P02-C06: PGA, PGV, PGD of the impulse and the boxcar equal their E11 closed forms.

    Impulse: PGA |A|, PGV |A| dt (triangle area), PGD |A| dt^2 (n - 1 - i) (the velocity |A| dt acts from t_i to
    the last sample). Boxcar: PGA |A|, PGV |A| L dt, PGD |A| L dt (t_{n-1} - t_c) with centroid
    t_c = t_s0 + (L - 1) dt / 2. Reference key: none (closed forms).
    """
    if fixture == "impulse":
        motion, pgv = _impulse(a), abs(a) * DT
        pgd = abs(a) * DT**2 * (N - 1 - I0)
    else:
        motion, pgv = _boxcar(a), abs(a) * L * DT
        pgd = abs(a) * L * DT * ((N - 1) * DT - (S0 * DT + (L - 1) * DT / 2))
    got = _values(PeakMotion(kinds=("PGA", "PGV", "PGD"))(motion, **_KW))
    params = {"amplitude": a, "dt": DT, "n": N} | (
        {"index": I0} if fixture == "impulse" else {"start": S0, "length": L}
    )
    pga = exact_ims(fixture, **params)["peak"]  # discrete peak |A| of the fixture generator
    assert_roundoff(abs(got["PGA"] - pga), scale=pga, n_ops=4, dtype=np.float64, label=f"C06 {fixture} A={a} PGA")
    assert_roundoff(abs(got["PGV"] - pgv), scale=pgv, n_ops=4 * N, dtype=np.float64, label=f"C06 {fixture} A={a} PGV")
    assert_roundoff(abs(got["PGD"] - pgd), scale=pgd, n_ops=8 * N, dtype=np.float64, label=f"C06 {fixture} A={a} PGD")


@pytest.mark.parametrize("a", AMPLITUDES)
@pytest.mark.parametrize("fixture", ["impulse", "boxcar"])
def test_arias_exact_on_fixtures(fixture, a):
    """P02-C06 (E11, E12): I_A = pi / (2 g_n) E_PL with the PL energy derived from the rectangle-rule energy.

    ``exact_ims(...)["energy"]`` is the rectangle sum A^2 n_box dt; the PL value is
    E_PL = E_rect - dt (a_0^2 + a_{n-1}^2) / 2 - (dt / 6) sum (a_{k+1} - a_k)^2, whose last sum is 2 A^2 for an
    interior impulse or boxcar, so E_PL = (2/3) A^2 dt (impulse) and A^2 dt (L - 1/3) (boxcar). Reference keys:
    standard_gravity (VERIFIED, via core.units); the factor pi / 2 is checked in ``test_arias_factor_derivation``.
    """
    if fixture == "impulse":
        motion, closed = _impulse(a), 2.0 / 3.0 * a**2 * DT
        params = {"amplitude": a, "dt": DT, "n": N, "index": I0}
    else:
        motion, closed = _boxcar(a), a**2 * DT * (L - 1.0 / 3.0)
        params = {"amplitude": a, "dt": DT, "n": N, "start": S0, "length": L}
    e_rect = exact_ims(fixture, **params)["energy"]
    e_pl = e_rect - DT * 0.0 / 2.0 - (DT / 6.0) * 2.0 * a**2  # end samples are 0 for both fixtures
    expected = math.pi / (2.0 * standard_gravity()) * e_pl
    assert_roundoff(abs(e_pl - closed), scale=closed, n_ops=8, dtype=np.float64, label=f"C06 {fixture} E_PL identity")
    got = _values(AriasIntensity()(motion, **_KW))["AI"]
    assert_roundoff(
        abs(got - expected), scale=expected, n_ops=4 * N + 8, dtype=np.float64, label=f"C06 {fixture} A={a} Arias"
    )


@pytest.mark.parametrize("a", AMPLITUDES)
@pytest.mark.parametrize("case", ["impulse", "boxcar", "adjacent-pair"])
def test_cav_exact_on_fixtures(case, a):
    """P02-C06 (E11): CAV of the impulse |A| dt, of the boxcar |A| L dt, of the adjacent pair 3 |A| dt / 2.

    The adjacent pair (+A at 100, -A at 101) exercises the sign-change branch: its middle segment is two
    triangles of area |A| dt / 4 each, i.e. dt (a^2 + b^2) / (2 (|a| + |b|)) = |A| dt / 2, and the two outer
    segments add |A| dt / 2 each. Reference key: none (closed forms).
    """
    motion, expected = {
        "impulse": (_impulse(a), abs(a) * DT),
        "boxcar": (_boxcar(a), abs(a) * L * DT),
        "adjacent-pair": (_pair(a, 100, 101), 1.5 * abs(a) * DT),
    }[case]
    got = _values(CAV()(motion, **_KW))["CAV"]
    assert_roundoff(abs(got - expected), scale=expected, n_ops=4 * N, dtype=np.float64, label=f"C06 {case} A={a} CAV")


@pytest.mark.parametrize("a", AMPLITUDES)
def test_peak_motion_exact_on_impulse_pair(a):
    """P02-C06 (E11): +A at 100 and -A at 140 give PGV |A| dt and PGD |A| dt^2 (140 - 100).

    The velocity is |A| dt between the impulses and 0 afterwards, so the displacement grows linearly to
    |A| dt * 40 dt and then stays constant (sample peak at the last sample). Reference key: none.
    """
    got = _values(PeakMotion(kinds=("PGV", "PGD"))(_pair(a, 100, 140), **_KW))
    pgv, pgd = abs(a) * DT, abs(a) * DT**2 * (140 - 100)
    assert_roundoff(abs(got["PGV"] - pgv), scale=pgv, n_ops=4 * N, dtype=np.float64, label=f"C06 pair A={a} PGV")
    assert_roundoff(abs(got["PGD"] - pgd), scale=pgd, n_ops=8 * N, dtype=np.float64, label=f"C06 pair A={a} PGD")


def _levels(name: str) -> tuple[float, float]:
    """Parse ``D<lo>-<hi>`` into fractions through ``core.units.convert_dimensionless`` (percent to one)."""
    match = re.fullmatch(r"D(\d+)-(\d+)", name)
    assert match is not None
    lo, hi = (float(convert_dimensionless(float(g), "%", "1")) for g in match.groups())
    return lo, hi


@pytest.mark.parametrize("a", AMPLITUDES)
@pytest.mark.parametrize("fixture", ["impulse", "boxcar"])
@pytest.mark.parametrize("name", ["D5-75", "D5-95"])
def test_significant_duration_exact_on_fixtures(name, fixture, a):
    """P02-C06 (E13): D<lo>-<hi> of the impulse and the boxcar equal their closed forms.

    Impulse (total energy (2/3) A^2 dt; the cubic ramp E = A^2 tau^3 / (3 dt^2)): dt [2 - (2 p_lo)^(1/3) -
    (2 (1 - p_hi))^(1/3)]; 5 % falls in the ramp up and 75 %, 95 % in the ramp down. Boxcar: the energy rate is A^2
    on the plateau (L = 64 > 7 samples needed for p = 0.05), so D = (p_hi - p_lo) dt (L - 1/3). The duration is
    independent of the sign and size of A. Reference key: none (closed forms; the D5-95 definition is tested in
    the reference_blocked test).
    """
    lo, hi = _levels(name)
    if fixture == "impulse":
        motion = _impulse(a)
        expected = DT * (2.0 - (2.0 * lo) ** (1.0 / 3.0) - (2.0 * (1.0 - hi)) ** (1.0 / 3.0))
    else:
        motion = _boxcar(a)
        expected = (hi - lo) * DT * (L - 1.0 / 3.0)
    got = float(SignificantDuration(names=(name,))(motion, **_KW).values[0])
    assert_roundoff(
        abs(got - expected),
        scale=DT * N,  # absolute time round-off: the record length sets the size of the index arithmetic
        n_ops=8 * N + 32,
        dtype=np.float64,
        label=f"C06 {fixture} A={a} {name}",
    )


@pytest.mark.parametrize("a", AMPLITUDES)
def test_rectangle_rule_arias_fails(a):
    """Non-vacuity: the rectangle-rule energy differs from the PL energy of the impulse by A^2 dt / 3.

    E_rect = A^2 dt (``exact_ims``) and E_PL = (2/3) A^2 dt, so a library that summed a^2 dt would miss the PL
    value by A^2 dt / 3, which exceeds the round-off bound of ``test_arias_exact_on_fixtures`` (same n_ops and
    scale). Reference key: none.
    """
    from eqhazard.testing.tolerances import roundoff_atol

    e_pl = 2.0 / 3.0 * a**2 * DT
    gap = abs(exact_ims("impulse", amplitude=a, dt=DT, n=N, index=I0)["energy"] - e_pl)
    assert_roundoff(abs(gap - a**2 * DT / 3.0), scale=a**2 * DT, n_ops=8, dtype=np.float64, label="C06 rect gap value")
    assert gap > roundoff_atol(4 * N + 8, e_pl, np.float64)


@pytest.mark.parametrize("a", AMPLITUDES)
def test_linear_husid_interpolation_fails_on_impulse(a):
    """Non-vacuity: linear interpolation of the Husid curve misses the cube-root crossing time by O(dt).

    On the impulse the Husid curve at samples 99, 100, 101 is 0, 1/2, 1, so linear interpolation puts the 5 %
    level at index 99 + 0.1 while the exact PL energy (E = A^2 tau^3 / (3 dt^2)) puts it at 99 + (0.1)^(1/3).
    The library value must equal the exact one at round-off and differ from the linear one by 0.364 dt.
    Reference key: none.
    """
    from eqhazard.testing.tolerances import roundoff_atol

    motion, level = _impulse(a), 0.05
    h = np.asarray(husid(motion.acc, motion.n_valid, motion.dt))[0]
    linear = float(np.interp(level, h[I0 - 1 : I0 + 2], np.arange(I0 - 1, I0 + 2)))
    exact = I0 - 1 + (2.0 * level) ** (1.0 / 3.0)
    got = float(crossing_time(motion.acc, motion.n_valid, motion.dt, jnp.asarray(level))[0]) / DT
    assert_roundoff(
        abs(got - exact), scale=float(N), n_ops=8 * N + 32, dtype=np.float64, label=f"C06 A={a} cube-root index"
    )
    assert abs(linear - exact) > roundoff_atol(8 * N + 32, float(N), np.float64)
    assert_roundoff(
        abs(abs(linear - exact) - ((0.1) ** (1.0 / 3.0) - 0.1)),
        scale=1.0,
        n_ops=16,
        dtype=np.float64,
        label="C06 linear-interpolation gap value",
    )


def test_arias_factor_derivation():
    """Derive and check E12 (arias1970): the factor pi / 2.

    The energy per unit mass held by an undamped oscillator after the motion, integrated over frequency, is
    pi / 2 times int a^2 dt.

    SymPy route for a(t) = exp(-t^2): F(w) = int a exp(i w t) dt, E(w) = |F|^2 / 2, then
    int_0^inf E dw divided by int a^2 dt must equal pi / 2 exactly (the 1 / g_n of the weight normalisation is
    ``core.units.standard_gravity`` and is exercised by ``test_arias_exact_on_fixtures``). Reference key: none read
    here; the registry quote check is the reference_blocked test.
    """
    t = sympy.Symbol("t", real=True)
    w = sympy.Symbol("w", positive=True)
    a = sympy.exp(-(t**2))
    f = sympy.integrate(a * sympy.exp(sympy.I * w * t), (t, -sympy.oo, sympy.oo))
    energy = sympy.simplify(sympy.Abs(f) ** 2 / 2)
    spectral = sympy.integrate(energy, (w, 0, sympy.oo))
    temporal = sympy.integrate(a**2, (t, -sympy.oo, sympy.oo))
    assert sympy.simplify(spectral / temporal - sympy.pi / 2) == 0
