# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Magnitude-frequency distributions and seismic moment: truncated Gutenberg-Richter and Youngs and Coppersmith (1985).

Governing equations (contract phase-04 E11 to E16; ``beta = b ln 10``, ``gamma = ln(10) / k``)
    E11 (Hanks and Kanamori 1979, eq. 7: ``M = (2/3) log10 M0 - 10.7`` with M0 in dyne cm). The constants and the
    functions ``moment_from_magnitude``, ``magnitude_from_moment`` and ``moment_magnitude_constants`` live ONLY in
    ``eqhazard.core.units`` (DECISIONS-08 D4); this module defines none of them and types no moment magnitude
    constant. ``M0 = K exp(gamma M)`` with ``K = moment_from_magnitude(0)`` and ``gamma = ln(10) / k``.
    E12 truncated Gutenberg-Richter (Youngs and Coppersmith 1985, eqs. 5 to 9): with ``X = m_max - m_min`` the CDF is
    ``F(m) = expm1(-beta (m - m_min)) / expm1(-beta X)`` on ``[m_min, m_max]``, 0 below and 1 above; the incremental
    rate of the bin of centre ``m_i`` and width ``Delta`` is ``N [F(m_i + Delta/2) - F(m_i - Delta/2)]`` with both
    edges clipped to ``[m_min, m_max]``. Bins that tile ``[m_min, m_max]`` telescope to ``N``.
    E13 moment per event of E12:
    ``E[exp(gamma m)] = beta exp(gamma m_min) X exprel((gamma - beta) X) / (-expm1(-beta X))``
    with ``exprel(z) = expm1(z) / z`` (``exprel(0) = 1``); ``gamma = beta`` (``b = 1 / k``) is a removable point
    handled by a Taylor polynomial below ``z_s = u_mach^(1/4)`` (computed from ``jnp.finfo``). Moment rate
    ``N K E[exp(gamma m)]``. Paper form (Youngs and Coppersmith eq. 11): ``mu A S = b N M0^u exp(-beta (m^u - m^0)) /
    ((c - b)(1 - exp(-beta (m^u - m^0))))`` with ``log M0 = c m + d``; the same integral,
    ``(c - b) ln 10 = gamma - beta``.
    E14 characteristic model (Youngs and Coppersmith 1985, Figure 10 and eqs. 15 to 17). ``m_c = m_max - Delta2``,
    ``X = m_c - m_min``. Exponential part on ``[m_min, m_c]`` truncated at ``m_c``, uniform box on ``(m_c, m_max]``
    whose density equals the exponential density at ``m_c - Delta1``:
    ``D = 1 - exp(-beta X)``, ``h = beta exp(-beta (X - Delta1)) / D``, ``C = Delta2 h``,
    ``f = beta exp(-beta (m - m_min)) / (D (1 + C))`` on ``[m_min, m_c]`` and ``f = h / (1 + C)`` on the box;
    ``F(m) = (1 - exp(-beta (m - m_min))) / (D (1 + C))`` on the first piece and
    ``1 / (1 + C) + (m - m_c) C / (Delta2 (1 + C))`` on the box, evaluated branch-free as
    ``F = ([-expm1(-beta (clip(m, m_min, m_c) - m_min))] / D + h (clip(m, m_c, m_max) - m_c)) / (1 + C)``.
    Moment per event: ``{beta exp(gamma m_min) X exprel((gamma - beta) X) / D + h exp(gamma m_c) Delta2
    exprel(gamma Delta2)} / (1 + C)``.
    E15 moment balance (Aki 1966; Youngs and Coppersmith eq. 3): ``Mdot = mu A s_dot`` and
    ``N = Mdot / (K E[exp(gamma m)])``, exact, no iteration.
    E16 binned moment rate ``sum_i r_i K exp(gamma m_i)``; for bins whose edges include
    ``m_min``, ``m_c`` and ``m_max`` the error against E13 or E14 is ``O(Delta^2)``
    (midpoint rule on each smooth piece).
First-step source reading (lesson 6; page images read, not an OCR layer)
    Youngs and Coppersmith (1985), BSSA 75(4):939-964, pdf pages 4 to 17: eq. (4) ``log M0 = c m + d`` with
    ``c = 1.5`` and ``d = 16.1`` attributed to Hanks and Kanamori (1979); eq. (6) ``N(m) = N(m0) exp(-beta (m - m0))``,
    ``beta = b ln 10``; eq. (8) and (9) the truncated density and ``N(m)``; eq. (11) the moment balance; Figure 10 and
    eq. (15): exponential up to ``m'``, uniform ``n(m^c)`` on ``[m^u - Delta m_c, m^u]``; text: ``Delta m_c = 1/2``,
    ``m' = m^u - Delta m_c``, ``n(m^c) ~ n(m' - 1)`` (so ``Delta1 = 1``); eq. (17)
    ``N(m^c) = b ln(10) (N(m0) - N(m^c)) exp(-beta (m^u - m0 - 3/2)) / (2 (1 - exp(-beta (m^u - m0 - 1/2))))``, which is
    ``C / (1 + C)`` of E14 with ``Delta2 = 1/2``, ``Delta1 = 1`` (checked by hand). Hanks and Kanamori (1979), JGR
    84(B5):2348-2350: abstract and eq. (7) ``M = (2/3) log M0 - 10.7``; eq. (4) ``log M0 = 1.5 Mw + 16.1``.
    Differences from the contract found: (1) the paper's slip-rate constraint writes the exponential part with
    ``N(m0) - N(m^c)`` (the non-characteristic rate) while E14 normalizes the whole density; they are the same model
    with ``N(m0) - N(m^c) = N / (1 + C)``. (2) Youngs and Coppersmith use ``d = 16.1`` (``log M0 = 1.5 m + 16.1``), the
    form of HK eq. 4, whereas E11 uses eq. 7 with 10.7; ``(2/3) 16.1 = 10.733`` differs from 10.7, a factor
    ``10^0.05`` in K. This module follows E11. (3) The paper fixes ``Delta1 = 1`` and ``Delta2 = 1/2`` as simplifying
    assumptions; they are constructor fields here. Values are verified separately by the auditor and are not typed here.
Design accuracy
    CDF and rates are accurate to a few ``u_mach`` (``expm1``, ``clip``); bins that tile the range sum to ``N`` with
    ``n_ops = 4 n_bins + 16``. Closed-form moments are accurate to ``n_ops = 16 + 4 ceil(gamma m_max + beta m_max)``.
AD modes and non-smooth points
    ``{"jvp", "vjp"}`` in every array field; no loop, so nothing else holds. Non-smooth: a bin edge at ``m_min``,
    ``m_c`` or ``m_max`` (CDF kinks), and ``m_max -> m_min``. ``gamma = beta`` is NOT non-smooth (safe ``exprel``).
Invariants
    None claimed from the catalog.
Provenance behaviour
    Not applicable: an MFD is not a motion, so no ``Provenance`` tag exists. Each class returns a record of its
    definition and registry keys from ``provenance_record()`` (units, equation numbers, keys read).
Validity range
    ``b > 0``, ``m_max > m_min``, ``bin_width > 0``; YC85 also ``m_c - m_min > Delta1 > 0`` and ``Delta2 > 0``.
    Violations raise ``ValueError`` for concrete inputs and ``eqx.error_if`` errors for traced inputs.
Known limitations
    Rates are per bin of a static width; a bin that straddles ``m_max`` keeps only its part inside the range.
"""

import math
from typing import Any, ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.core.interfaces import AbstractMFD, ModelEntry, ModelMetadata
from eqhazard.core.units import (
    convert_area,
    convert_length,
    moment_from_magnitude,
    moment_magnitude_constants,
)

__all__ = [
    "ENTRIES",
    "REFERENCE_KEYS",
    "TruncatedGR",
    "YoungsCoppersmith1985",
    "binned_moment_rate",
    "exprel",
    "fault_moment_rate",
    "moment_per_event",
]

ScalarF = Float[Array, ""] | float

_LN10 = math.log(10.0)  # ln 10, a mathematical constant (b-value to the exponential rate beta = b ln 10)
_YC_KEYS = ("youngs_coppersmith1985.delta_m1", "youngs_coppersmith1985.delta_m2")
_HK_DOI = "10.1029/JB084iB05p02348"  # Hanks and Kanamori (1979), the source of E11

_EXPREL_TAYLOR = (1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0)  # 1/(n+1)!, the series of expm1(z) / z
_QUARTER = 1.0 / 4.0


def exprel(z: Float[Array, "*b"]) -> Float[Array, "*b"]:
    """Return ``expm1(z) / z`` with ``exprel(0) = 1`` (E13 safe form); value and derivative continuous at 0.

    Parameters
    ----------
    z : Array
        Argument; floating dtype (an integer input is promoted to the default float).

    Returns
    -------
    Array
        Same shape and dtype as ``z``. For ``|z| <= z_s = u_mach^(1/4)`` the polynomial
        ``1 + z/2 + z^2/6 + z^3/24 + z^4/120`` (truncation error ``z^5 / 720``, below ``u_mach`` relative) is used,
        elsewhere ``expm1(z) / z``. The quotient argument is replaced by 1 inside the polynomial region, so the unused
        branch is finite and its gradient is not NaN.
    """
    z = jnp.asarray(z)
    if not jnp.issubdtype(z.dtype, jnp.floating):
        z = z.astype(jnp.result_type(float))
    z_s = (float(jnp.finfo(z.dtype).eps) / 2.0) ** _QUARTER
    small = jnp.abs(z) <= z_s
    z_safe = jnp.where(small, jnp.ones_like(z), z)
    poly = jnp.zeros_like(z)
    for coef in reversed(_EXPREL_TAYLOR):
        poly = poly * z + coef
    return jnp.where(small, poly, jnp.expm1(z_safe) / z_safe)


def _concrete(*xs: Any) -> bool:
    return not any(isinstance(x, Tracer) for x in xs)


def _guard_gr(b: Array, m_min: Array, m_max: Array) -> tuple[Array, Array, Array]:
    """Apply the traced-input checks ``b > 0`` and ``m_max > m_min`` through ``eqx.error_if`` (no-op when concrete).

    Concrete values were already checked at construction, so nothing is added to the trace in that case.
    """
    if _concrete(b, m_min, m_max):
        return b, m_min, m_max
    b = cast(Array, eqx.error_if(b, ~(b > 0), "b_value must be positive and finite"))
    m_max = cast(Array, eqx.error_if(m_max, ~(m_max > m_min), "m_max must exceed m_min"))
    return b, m_min, m_max


def _check_concrete_gr(b: Array, m_min: Array, m_max: Array, bin_width: float) -> None:
    """Raise ``ValueError`` for a non-positive or non-finite b-value, ``m_max <= m_min`` or a bad bin width."""
    if not (math.isfinite(bin_width) and bin_width > 0.0):
        raise ValueError(f"bin_width must be positive and finite, got {bin_width}")
    if _concrete(b, m_min, m_max):
        bf, lo, hi = float(b), float(m_min), float(m_max)
        if not (math.isfinite(bf) and bf > 0.0):
            raise ValueError(f"b_value must be positive and finite, got {bf}")
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"m_max must exceed m_min (finite), got m_min={lo}, m_max={hi}")


def _hk_gamma(dtype: Any) -> Array:
    """``gamma = ln(10) / k`` with the Hanks and Kanamori slope ``k`` read through ``core.units`` (E11)."""
    k, _ = moment_magnitude_constants()
    return jnp.asarray(_LN10 / k, dtype=dtype)


def _hk_prefactor(dtype: Any) -> Array:
    """``K = M0(M = 0)`` [N m] of E11 (``M0 = K exp(gamma M)``), from the single home in ``core.units``."""
    return moment_from_magnitude(jnp.zeros((), dtype=dtype))


def _gr_moment_per_event(b: Array, m_min: Array, m_max: Array, gamma: Array) -> Array:
    """E13: ``beta exp(gamma m_min) X exprel((gamma - beta) X) / (-expm1(-beta X))``."""
    beta, width = _LN10 * b, m_max - m_min
    return beta * jnp.exp(gamma * m_min) * width * exprel((gamma - beta) * width) / -jnp.expm1(-beta * width)


def _gr_cdf(m: Array, beta: Array, m_min: Array, m_max: Array) -> Array:
    """E12: ``expm1(-beta (clip(m) - m_min)) / expm1(-beta X)``; 0 below ``m_min`` and 1 at and above ``m_max``."""
    mc = jnp.clip(m, m_min, m_max)
    ratio = jnp.expm1(-beta * (mc - m_min)) / jnp.expm1(-beta * (m_max - m_min))
    # exactly 1 from m_max up in every dtype (vector and scalar expm1 may differ in the last bit)
    return jnp.where(m >= m_max, jnp.ones_like(ratio), ratio)


class TruncatedGR(AbstractMFD):
    """Final. Doubly truncated Gutenberg-Richter distribution (E12) with a static bin width.

    Parameters
    ----------
    b_value : scalar Array
        Gutenberg-Richter b-value, positive; ``beta = b ln 10``.
    m_min, m_max : scalar Array
        Truncation magnitudes, ``m_max > m_min``.
    total_rate : scalar Array
        Annual rate ``N`` of events in ``[m_min, m_max]`` [1/yr].
    bin_width : float
        Magnitude bin width ``Delta`` (static, positive).

    Notes
    -----
    E12 (Youngs and Coppersmith 1985, eq. 9). The fields are differentiable (``jvp``, ``vjp``); the CDF is
    kinked where a bin edge meets ``m_min`` or ``m_max``.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="source.mfd.truncated_gr",
        name="Truncated Gutenberg-Richter magnitude-frequency distribution",
        # why: the DOI of Youngs and Coppersmith (1985) and of Gutenberg and Richter (1944) are not confirmed; the
        # moment magnitude source (Hanks and Kanamori 1979) is the only DOI listed
        references=(_HK_DOI,),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("bin edge at m_min or m_max (CDF kink)", "m_max -> m_min"),
        family="mfd",
    )
    b_value: Float[Array, ""]
    m_min: Float[Array, ""]
    m_max: Float[Array, ""]
    total_rate: Float[Array, ""]
    bin_width: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the parameters (``ValueError`` for concrete values)."""
        _check_concrete_gr(self.b_value, self.m_min, self.m_max, self.bin_width)

    def cdf(self, m: Float[Array, "*b"]) -> Float[Array, "*b"]:
        """Return the E12 CDF ``F(m)`` (0 below ``m_min``, 1 at and above ``m_max``)."""
        b, m_min, m_max = _guard_gr(self.b_value, self.m_min, self.m_max)
        return _gr_cdf(jnp.asarray(m), _LN10 * b, m_min, m_max)

    def rates(self, m_bins: Float[Array, " magnitude"]) -> Float[Array, " magnitude"]:
        """Return the incremental rates ``N [F(m_i + Delta/2) - F(m_i - Delta/2)]`` [1/yr] (E12)."""
        m = jnp.asarray(m_bins)
        half = self.bin_width / 2.0
        return self.total_rate * (self.cdf(m + half) - self.cdf(m - half))

    def moment_rate(self) -> Float[Array, ""]:
        """Return the moment rate ``N K E[exp(gamma m)]`` [N m / yr] (E13; K and gamma from E11 via ``core.units``)."""
        return self.total_rate * _hk_prefactor(self.b_value.dtype) * moment_per_event(self)

    @classmethod
    def from_moment_rate(
        cls, b_value: ScalarF, m_min: ScalarF, m_max: ScalarF, moment_rate: ScalarF, bin_width: float
    ) -> "TruncatedGR":
        """Return the MFD balanced to ``moment_rate`` [N m / yr]: ``N = Mdot / (K E[exp(gamma m)])`` (E15, exact).

        Parameters
        ----------
        b_value, m_min, m_max : scalar or float
            As the fields.
        moment_rate : scalar or float
            Target moment rate [N m / yr].
        bin_width : float
            Static bin width.
        """
        unit = cls(
            jnp.asarray(b_value), jnp.asarray(m_min), jnp.asarray(m_max), jnp.ones_like(jnp.asarray(b_value)), bin_width
        )
        n = jnp.asarray(moment_rate) / (_hk_prefactor(unit.b_value.dtype) * moment_per_event(unit))
        return cls(unit.b_value, unit.m_min, unit.m_max, n, bin_width)

    @staticmethod
    def provenance_record() -> dict[str, str]:
        """Return the definition record of this MFD (no motion, so no ``Provenance`` tag)."""
        return {
            "equations": "E12 (CDF, rates), E13 (moment per event), E15 (moment balance)",
            "units": "rate 1/yr; moment rate N m/yr; magnitude dimensionless",
            "reference_keys": "hanks_kanamori1979.slope, hanks_kanamori1979.offset (through core.units only)",
        }


def moment_per_event(mfd: "TruncatedGR | YoungsCoppersmith1985", *, gamma: ScalarF | None = None) -> Float[Array, ""]:
    """Return ``E[exp(gamma m)]`` of the MFD density (E13 for truncated GR).

    Parameters
    ----------
    mfd : TruncatedGR or YoungsCoppersmith1985
        The distribution.
    gamma : scalar or float, optional
        Exponent of ``M0 = K exp(gamma M)``; ``None`` means ``ln(10) / k`` from the Hanks and Kanamori slope (E11).

    Returns
    -------
    scalar Array
        The expectation (dimensionless); multiply by ``N K`` for the moment rate.
    """
    dtype = mfd.b_value.dtype
    g = _hk_gamma(dtype) if gamma is None else jnp.asarray(gamma, dtype=dtype)
    if isinstance(mfd, YoungsCoppersmith1985):
        args = _guard_yc(mfd.b_value, mfd.m_min, mfd.m_max, mfd.delta_m1, mfd.delta_m2)
        return _yc_moment_per_event(*args, g)
    b, m_min, m_max = _guard_gr(mfd.b_value, mfd.m_min, mfd.m_max)
    return _gr_moment_per_event(b, m_min, m_max, g)


def fault_moment_rate(shear_modulus: ScalarF, length: ScalarF, width: ScalarF, slip_rate: ScalarF) -> Float[Array, ""]:
    """Return the fault moment rate ``mu A s_dot`` [N m / yr] (E15; Aki 1966, Youngs and Coppersmith eq. 3).

    Parameters
    ----------
    shear_modulus : scalar or float
        Rigidity ``mu`` [Pa].
    length, width : scalar or float
        Fault plane length and down-dip width [km].
    slip_rate : scalar or float
        Seismic slip rate [mm/yr].
    """
    area = convert_area(jnp.asarray(length) * jnp.asarray(width), "km^2", "m^2")
    return jnp.asarray(shear_modulus) * area * convert_length(jnp.asarray(slip_rate), "mm", "m")


def binned_moment_rate(
    mfd: AbstractMFD,
    m_bins: Float[Array, " magnitude"],
    *,
    gamma: ScalarF | None = None,
    prefactor: ScalarF | None = None,
) -> Float[Array, ""]:
    """Return ``sum_i r_i K exp(gamma m_i)`` [N m / yr] (E16).

    Parameters
    ----------
    mfd : AbstractMFD
        Distribution providing ``rates``.
    m_bins : Array of shape ``(magnitude,)``
        Bin centres.
    gamma, prefactor : scalar or float, optional
        ``gamma`` and ``K`` of ``M0 = K exp(gamma M)``; ``None`` means the Hanks and Kanamori values through
        ``core.units`` (E11). Passing both avoids reading the registry.
    """
    m = jnp.asarray(m_bins)
    g = _hk_gamma(m.dtype) if gamma is None else jnp.asarray(gamma, dtype=m.dtype)
    k0 = _hk_prefactor(m.dtype) if prefactor is None else jnp.asarray(prefactor, dtype=m.dtype)
    return jnp.sum(mfd.rates(m) * k0 * jnp.exp(g * m))


def _check_concrete_yc(b: Array, m_min: Array, m_max: Array, d1: Array, d2: Array, bin_width: float) -> None:
    """Raise ``ValueError`` unless ``b > 0``, ``delta_m1, delta_m2 > 0`` and ``m_c - m_min > delta_m1`` (E14)."""
    _check_concrete_gr(b, m_min, m_max, bin_width)
    if _concrete(b, m_min, m_max, d1, d2):
        a1, a2 = float(d1), float(d2)
        if not (math.isfinite(a1) and a1 > 0.0):
            raise ValueError(f"delta_m1 must be positive and finite, got {a1}")
        if not (math.isfinite(a2) and a2 > 0.0):
            raise ValueError(f"delta_m2 must be positive and finite, got {a2}")
        if not float(m_max) - a2 - float(m_min) > a1:
            raise ValueError(
                f"m_max - delta_m2 - m_min must exceed delta_m1 (E14), got {float(m_max) - a2 - float(m_min)}"
            )


def _guard_yc(b: Array, m_min: Array, m_max: Array, d1: Array, d2: Array) -> tuple[Array, Array, Array, Array, Array]:
    """Apply the traced-input checks of E14 through ``eqx.error_if`` (no-op when every input is concrete)."""
    if _concrete(b, m_min, m_max, d1, d2):
        return b, m_min, m_max, d1, d2
    b, m_min, m_max = _guard_gr(b, m_min, m_max)
    d2 = cast(Array, eqx.error_if(d2, ~(d2 > 0), "delta_m2 must be positive and finite"))
    d1 = cast(Array, eqx.error_if(d1, ~((d1 > 0) & (m_max - d2 - m_min > d1)), "delta_m1 must lie in (0, m_c - m_min)"))
    return b, m_min, m_max, d1, d2


def _yc_pieces(b: Array, m_min: Array, m_max: Array, d1: Array, d2: Array) -> tuple[Array, Array, Array, Array, Array]:
    """Return ``beta, m_c, D, h, C`` of E14 (``D = 1 - exp(-beta X)``, ``h = beta exp(-beta (X - d1)) / D``)."""
    beta = _LN10 * b
    m_c = m_max - d2
    width = m_c - m_min
    big_d = -jnp.expm1(-beta * width)
    h = beta * jnp.exp(-beta * (width - d1)) / big_d
    return beta, m_c, big_d, h, d2 * h


def _yc_cdf(m: Array, b: Array, m_min: Array, m_max: Array, d1: Array, d2: Array) -> Array:
    """E14: ``([-expm1(-beta (clip(m, m_min, m_c) - m_min))] / D + h (clip(m, m_c, m_max) - m_c)) / (1 + C)``."""
    beta, m_c, big_d, h, c = _yc_pieces(b, m_min, m_max, d1, d2)
    expo = -jnp.expm1(-beta * (jnp.clip(m, m_min, m_c) - m_min)) / big_d
    box = h * (jnp.clip(m, m_c, m_max) - m_c)
    ratio = (expo + box) / (1 + c)
    return jnp.where(m >= m_max, jnp.ones_like(ratio), ratio)


def _yc_moment_per_event(b: Array, m_min: Array, m_max: Array, d1: Array, d2: Array, gamma: Array) -> Array:
    """E14: ``{beta e^{g m_min} X exprel((g - beta) X) / D + h e^{g m_c} d2 exprel(g d2)} / (1 + C)``."""
    beta, m_c, big_d, h, c = _yc_pieces(b, m_min, m_max, d1, d2)
    expo = beta * jnp.exp(gamma * m_min) * (m_c - m_min) * exprel((gamma - beta) * (m_c - m_min)) / big_d
    box = h * jnp.exp(gamma * m_c) * d2 * exprel(gamma * d2)
    return (expo + box) / (1 + c)


class YoungsCoppersmith1985(AbstractMFD):
    """Final. Youngs and Coppersmith (1985) characteristic magnitude distribution (E14) with a static bin width.

    Parameters
    ----------
    b_value : scalar Array
        b-value of the exponential part, positive.
    m_min, m_max : scalar Array
        Minimum and maximum magnitude; the box occupies ``(m_max - delta_m2, m_max]``.
    total_rate : scalar Array
        Annual rate ``N`` of events in ``[m_min, m_max]`` [1/yr].
    delta_m1 : scalar Array
        Offset below ``m_c`` at which the box density equals the exponential density; ``0 < delta_m1 < m_c - m_min``.
    delta_m2 : scalar Array
        Width of the characteristic box, positive.
    bin_width : float
        Magnitude bin width (static, positive).

    Notes
    -----
    E14 (Youngs and Coppersmith 1985, Figure 10 and eqs. 15 and 17). ``from_reference`` reads the two offsets from the
    registry; the constructor takes them as values (no defaults). Differentiable in every array field (``jvp``,
    ``vjp``); the CDF is kinked where a bin edge meets ``m_min``, ``m_c`` or ``m_max``.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="source.mfd.youngs_coppersmith1985",
        name="Youngs and Coppersmith (1985) characteristic magnitude-frequency distribution",
        # why: the DOI of Youngs and Coppersmith (1985) is not confirmed; only the moment magnitude source is listed
        references=(_HK_DOI,),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=("bin edge at m_min, m_c or m_max (CDF kink)", "m_max -> m_min"),
        family="mfd",
    )
    b_value: Float[Array, ""]
    m_min: Float[Array, ""]
    m_max: Float[Array, ""]
    total_rate: Float[Array, ""]
    delta_m1: Float[Array, ""]
    delta_m2: Float[Array, ""]
    bin_width: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the parameters (``ValueError`` for concrete values)."""
        _check_concrete_yc(self.b_value, self.m_min, self.m_max, self.delta_m1, self.delta_m2, self.bin_width)

    def cdf(self, m: Float[Array, "*b"]) -> Float[Array, "*b"]:
        """Return the E14 CDF (0 below ``m_min``, ``1 / (1 + C)`` at ``m_c``, 1 at and above ``m_max``)."""
        b, m_min, m_max, d1, d2 = _guard_yc(self.b_value, self.m_min, self.m_max, self.delta_m1, self.delta_m2)
        return _yc_cdf(jnp.asarray(m), b, m_min, m_max, d1, d2)

    def rates(self, m_bins: Float[Array, " magnitude"]) -> Float[Array, " magnitude"]:
        """Return the incremental rates ``N [F(m_i + Delta/2) - F(m_i - Delta/2)]`` [1/yr] (E14)."""
        m = jnp.asarray(m_bins)
        half = self.bin_width / 2.0
        return self.total_rate * (self.cdf(m + half) - self.cdf(m - half))

    def moment_rate(self) -> Float[Array, ""]:
        """Return the moment rate ``N K E[exp(gamma m)]`` [N m / yr] (E14; K and gamma from E11 via ``core.units``)."""
        return self.total_rate * _hk_prefactor(self.b_value.dtype) * moment_per_event(self)

    @classmethod
    def from_moment_rate(
        cls,
        b_value: ScalarF,
        m_min: ScalarF,
        m_max: ScalarF,
        delta_m1: ScalarF,
        delta_m2: ScalarF,
        moment_rate: ScalarF,
        bin_width: float,
    ) -> "YoungsCoppersmith1985":
        """Return the MFD balanced to ``moment_rate`` [N m / yr]: ``N = Mdot / (K E[exp(gamma m)])`` (E15, exact)."""
        b = jnp.asarray(b_value)
        unit = cls(
            b,
            jnp.asarray(m_min),
            jnp.asarray(m_max),
            jnp.ones_like(b),
            jnp.asarray(delta_m1),
            jnp.asarray(delta_m2),
            bin_width,
        )
        n = jnp.asarray(moment_rate) / (_hk_prefactor(b.dtype) * moment_per_event(unit))
        return cls(unit.b_value, unit.m_min, unit.m_max, n, unit.delta_m1, unit.delta_m2, bin_width)

    @classmethod
    def from_reference(
        cls, b_value: ScalarF, m_min: ScalarF, m_max: ScalarF, total_rate: ScalarF, bin_width: float
    ) -> "YoungsCoppersmith1985":
        """Return the model with the two offsets read from the registry (``UnverifiedReference`` until VERIFIED)."""
        from eqhazard.testing.provenance import reference  # lazy: the library never imports testing at module level

        d1 = float(reference(_YC_KEYS[0]).value)  # pyright: ignore[reportArgumentType]  # why: scalar entry
        d2 = float(reference(_YC_KEYS[1]).value)  # pyright: ignore[reportArgumentType]  # why: scalar entry
        b = jnp.asarray(b_value)
        return cls(
            b,
            jnp.asarray(m_min),
            jnp.asarray(m_max),
            jnp.asarray(total_rate),
            jnp.asarray(d1, dtype=b.dtype),
            jnp.asarray(d2, dtype=b.dtype),
            bin_width,
        )

    @staticmethod
    def provenance_record() -> dict[str, str]:
        """Return the definition record of this MFD (no motion, so no ``Provenance`` tag)."""
        return {
            "equations": "E14 (CDF, rates, moment per event), E15 (moment balance)",
            "units": "rate 1/yr; moment rate N m/yr; magnitude dimensionless",
            "reference_keys": ", ".join(
                (*_YC_KEYS, "hanks_kanamori1979.slope, hanks_kanamori1979.offset (core.units)")
            ),
        }


def _smoke() -> dict[str, Any]:
    return {}


def _truncated_gr() -> TruncatedGR:
    # design values of a synthetic MFD (not published values)
    one = jnp.asarray(1.0)
    return TruncatedGR(b_value=0.9 * one, m_min=5.0 * one, m_max=7.5 * one, total_rate=0.1 * one, bin_width=0.5)


def _youngs_coppersmith() -> YoungsCoppersmith1985:
    # b-value, magnitude range and rate are design values; the offsets come from the registry (raises until VERIFIED)
    one = jnp.asarray(1.0)
    return YoungsCoppersmith1985.from_reference(0.9 * one, 5.0 * one, 7.5 * one, 0.1 * one, 0.5)


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(TruncatedGR.metadata, factory=_truncated_gr, smoke_case=_smoke),
    ModelEntry(YoungsCoppersmith1985.metadata, factory=_youngs_coppersmith, smoke_case=_smoke),
)

# entry key -> registry keys its factory reads (the Hanks and Kanamori keys are read only by moment_rate)
REFERENCE_KEYS: dict[str, tuple[str, ...]] = {
    "source.mfd.truncated_gr": (),
    "source.mfd.youngs_coppersmith1985": _YC_KEYS,
}
