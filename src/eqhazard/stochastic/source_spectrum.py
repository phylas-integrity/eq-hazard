# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Source spectra of the Boore (2003) stochastic point-source model: omega-square and two-corner shapes.

Governing equations (contract phase-08 E6 and E7; equation numbers below are the paper's)
    E6 (eq 4): ``f_0 = c_B beta_s (dsigma / M0)^(1/3)`` with ``beta_s`` in km/s, ``dsigma`` in bar and ``M0`` in
    dyne cm. ``c_B`` is a field of ``BruneSource`` (no default); production reads it with
    ``brune_constant_from_reference()``. The unit changes are ``core.units`` calls.
    E7 (eqs 5 to 7, Table 2): ``E_s(f) = C M0 S(f)`` [m s] with ``C = <R_tp> V F / (4 pi rho_s beta_s^3 R0)`` in SI
    (the paper's ``10^-20`` factor is a unit change; everything here is SI). ``BruneSource``:
    ``S = 1 / (1 + (f / f_0)^2)`` (Table 2 row Fea96, the omega-square model). ``TwoCornerSource``:
    ``S = (1 - eps) / (1 + (f / f_a)^2) + eps / (1 + (f / f_b)^2)`` (Table 2 rows AB95 and AS00).
    ``as00_corners`` evaluates the Table 3 AS00 row. The acceleration source is ``(2 pi f)^2 E_s(f)``. NOT
    implemented: Table 2 shapes BC92, H96, J97; Table 3 rows BC92, AB95, H96, J97.
Source reading (mandatory step 0, lesson 6; Boore, D. M. 2003, Pure Appl. Geophys. 160, pp. 639 to 642; the rendered
pages 640 and 641 were read as images and agree with the text layer except where noted)
    p. 640: "Following BRUNE (1970, 1971), the corner frequency is given by the following equation:
    f_0 = 4.9 x 10^6 beta_s (dsigma / M0)^(1/3), (4) where f_0 is in Hz, beta_s (the shear-wave velocity in the
    vicinity of the source) in km/s, dsigma in bars, and M0 in dyne-cm." "E(M0, f) = C M0 S(M0, f), (5) where C is a
    constant, given below, and S(M0, f) is the displacement source spectrum, given by the equation
    S(M0, f) = S_a(M0, f) x S_b(M0, f), (6) and S_a, S_b for the various models ... are given in Table 2."
    p. 641 Table 2 (rendered): row AB95 ``S_a = (1 - eps) / (1 + (f / f_a)^2) + eps / (1 + (f / f_b)^2)``, ``S_b = 1``;
    row Fea96 ``S_a = 1 / (1 + (f / f_a)^2)``, ``S_b = 1`` ("This is the omega-square model"); row AS00 same form as
    AB95. Eq (7): ``C = <R_THETA,PHI> V F / (4 pi rho_s beta_s^3 R0)``, ``V`` the partition of shear-wave energy into
    horizontal components (1 / sqrt 2), ``F`` the free surface effect (2), ``rho_s`` and ``beta_s`` density and
    shear-wave velocity near the source, ``R0`` a reference distance usually 1 km; "if ground motion is to be in cm and
    rho_s, beta_s and R0 are in units of gm/cc, km/s and km, respectively, then C in equation (7) should be multiplied
    by the factor 10^-20. It is probably safer to convert all quantities into common units."
    p. 641 Table 3 AS00 row: ``M >= 2.4: log f_a = 2.181 - 0.496 M, log f_b = 2.41 - 0.408 M,
    log eps = 0.605 - 0.255 M``;
    ``M < 2.4: log f_a = log f_b = 1.431 - 0.5 (M - 2.4), log eps = 0.0``.
    Agreement with the contract: E6, E7 and the Table 3 AS00 form match. Two observations for the conductor, neither
    changes code. (1) Table 3 footnote (dagger) says the AS00 branch magnitude "corresponds to the point at which
    f_a = f_b", but at M = 2.4 the printed high-branch rows give ``log f_a = 0.991`` and ``log f_b = 1.431``; what is
    continuous across the branch is ``log f_b`` (equal to the low-branch 1.431) and ``log eps = -0.007`` (about 0, the
    ``eps = 1`` point, as for the AB95 footnote), so the spectrum shape is continuous to the printed digits while
    ``f_a`` is not. (2) The low-branch ``log eps = 0.0`` is irrelevant there (``f_a = f_b`` makes S independent of
    eps). The printed constant is ``4.9 x 10^6`` (two significant figures).
Table layout of ``as00_corners`` (a proposal to the provenance auditor, who fixes the CSV of the leaf
``boore2003_smsim.table3_as00``): a ``(7, 3)`` array. Rows 0 to 2 are the high-magnitude branch for ``log10 f_a``,
``log10 f_b``, ``log10 eps``; rows 3 to 5 the low-magnitude branch for the same three; row 6 holds the branch
magnitude in column 0. Columns of rows 0 to 5 are ``(intercept, slope, m_ref)`` with
``log10 q = intercept + slope (M - m_ref)`` (slope signed as in ``2.181 - 0.496 M``: intercept 2.181, slope -0.496,
m_ref 0; the low rows have m_ref = 2.4). Unused cells are 0.
Design accuracy
    Closed form; round-off only (``assert_roundoff``). No discretization error.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in every array field of both sources. Non-smooth: none on the open domain of the fields;
    ``as00_corners`` is non-smooth in M at the branch magnitude (``jnp.where``, both branches finite).
Invariants
    ``E_s(0) = C M0`` (``S(0) = 1``); ``M0 f_0^3`` is constant at fixed stress and beta (Aki 1967, paper eq 3);
    ``f_a = f_b`` collapses the two-corner shape to the Brune shape; no reference call at construction or evaluation.
Provenance behaviour
    Arrays only; no ``Motion`` is built here.
Validity range
    All fields positive; ``0 <= eps_s <= 1``; ``f_a <= f_b``. Concrete violations raise ``ValueError`` at construction;
    traced violations raise through ``eqx.error_if`` in ``displacement``.
Known limitations
    Magnitude to moment is not defined here (DECISIONS-08 D4, E5): callers use ``eqhazard.core.units``
    (``moment_from_magnitude``). Only the shapes listed above are implemented.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from eqhazard.core import units
from eqhazard.stochastic._components import AbstractSourceSpectrum
from eqhazard.testing.provenance import reference

__all__ = [
    "BruneSource",
    "TwoCornerSource",
    "acceleration_source",
    "as00_corners",
    "brune_constant_from_reference",
]

_CUBE_ROOT = 1.0 / 3.0  # structural: M0 f_0^3 = constant (eq 3)


def _scalar(x: Any) -> Float[Array, ""]:
    return jnp.asarray(x)


def _is_traced(*xs: Array) -> bool:
    return any(isinstance(x, jax.core.Tracer) for x in xs)


def _violations(positive: dict[str, Array], extra: dict[str, Array]) -> dict[str, Array]:
    """Map each validity-rule name to a boolean array that is True when the rule is violated."""
    out = {n: ~(v > 0) for n, v in positive.items()}  # ``~(v > 0)`` also flags NaN
    out.update(extra)
    return out


def _check(positive: dict[str, Array], extra: dict[str, Array]) -> None:
    """Raise ``ValueError`` naming the offending fields when every value is concrete (else do nothing)."""
    if _is_traced(*positive.values(), *extra.values()):
        return
    bad = [n for n, v in _violations(positive, extra).items() if bool(jnp.any(v))]
    if bad:
        raise ValueError(f"invalid source parameters (must be positive, 0 <= eps_s <= 1, f_a <= f_b): {', '.join(bad)}")


def _guard(x: Array, positive: dict[str, Array], extra: dict[str, Array]) -> Array:
    """Attach run-time validity checks to ``x`` when the fields are traced (``eqx.error_if``); identity otherwise."""
    if not _is_traced(*positive.values(), *extra.values()):
        return x
    for name, bad in _violations(positive, extra).items():
        x = eqx.error_if(x, jnp.any(bad), f"invalid source parameter: {name}")
    return x


def _constant_c(
    rho: Array, beta: Array, radiation: Array, partition: Array, free_surface: Array, r_ref_km: Array
) -> Array:
    """E7 constant ``C = <R> V F / (4 pi rho beta^3 R0)`` in SI (``R0`` in metres)."""
    r0 = units.convert_length(r_ref_km, "km", "m")
    return radiation * partition * free_surface / (4.0 * jnp.pi * rho * beta**3 * r0)


class BruneSource(AbstractSourceSpectrum):
    """Omega-square source (Boore 2003 Table 2 row Fea96) with the Brune corner frequency of eq (4) (E6, E7).

    Parameters
    ----------
    m0 : scalar Array
        Seismic moment [N m].
    stress : scalar Array
        Stress drop ``dsigma`` [Pa].
    beta, rho : scalar Array
        Shear-wave velocity [m/s] and density [kg/m^3] in the source region.
    radiation, partition, free_surface : scalar Array
        ``<R_tp>``, ``V`` and ``F`` of eq (7) [-].
    r_ref : scalar Array
        Reference distance ``R0`` [km].
    c_brune : scalar Array
        The constant ``c_B`` of eq (4) in Boore's units (Hz, with beta in km/s, dsigma in bar, M0 in dyne cm); no
        default (see ``brune_constant_from_reference``).
    """

    m0: Float[Array, ""] = eqx.field(converter=_scalar)
    stress: Float[Array, ""] = eqx.field(converter=_scalar)
    beta: Float[Array, ""] = eqx.field(converter=_scalar)
    rho: Float[Array, ""] = eqx.field(converter=_scalar)
    radiation: Float[Array, ""] = eqx.field(converter=_scalar)
    partition: Float[Array, ""] = eqx.field(converter=_scalar)
    free_surface: Float[Array, ""] = eqx.field(converter=_scalar)
    r_ref: Float[Array, ""] = eqx.field(converter=_scalar)
    c_brune: Float[Array, ""] = eqx.field(converter=_scalar)

    def _positive(self) -> dict[str, Array]:
        return {
            "m0": self.m0,
            "stress": self.stress,
            "beta": self.beta,
            "rho": self.rho,
            "radiation": self.radiation,
            "partition": self.partition,
            "free_surface": self.free_surface,
            "r_ref": self.r_ref,
            "c_brune": self.c_brune,
        }

    def __check_init__(self) -> None:
        """Raise ``ValueError`` for a concrete field that is not positive."""
        _check(self._positive(), {})

    def corner_frequency(self) -> Float[Array, ""]:
        """Return ``f_0`` of eq (4) [Hz] (E6), converting to Boore's units through ``core.units``.

        Returns
        -------
        scalar Array
            Corner frequency [Hz].
        """
        beta_kms = units.convert_velocity(self.beta, "m/s", "km/s")
        stress_bar = units.convert_stress(self.stress, "Pa", "bar")
        m0_dyne_cm = units.convert_moment(self.m0, "N*m", "dyne*cm")
        return self.c_brune * beta_kms * (stress_bar / m0_dyne_cm) ** _CUBE_ROOT

    def displacement(self, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Return ``E_s(f) = C M0 / (1 + (f / f_0)^2)`` [m s] (E7).

        Parameters
        ----------
        f : Array of shape ``(freq,)``
            Frequencies [Hz].

        Returns
        -------
        Array of shape ``(freq,)``
            Displacement source spectrum [m s].
        """
        c = _constant_c(self.rho, self.beta, self.radiation, self.partition, self.free_surface, self.r_ref)
        f0 = self.corner_frequency()
        out = c * self.m0 / (1.0 + (f / f0) ** 2)
        return _guard(out, self._positive(), {})

    def duration_corner(self) -> Float[Array, ""]:
        """Return ``f_0`` [Hz], the corner of the source duration of E12."""
        return self.corner_frequency()


class TwoCornerSource(AbstractSourceSpectrum):
    """Two-corner source (Boore 2003 Table 2 rows AB95 and AS00) (E7).

    Parameters
    ----------
    m0 : scalar Array
        Seismic moment [N m].
    f_a, f_b : scalar Array
        Corner frequencies [Hz], ``f_a <= f_b``.
    eps_s : scalar Array
        Moment ratio ``eps`` of Table 2 [-], ``0 <= eps_s <= 1``.
    beta, rho : scalar Array
        Shear-wave velocity [m/s] and density [kg/m^3] in the source region.
    radiation, partition, free_surface : scalar Array
        ``<R_tp>``, ``V`` and ``F`` of eq (7) [-].
    r_ref : scalar Array
        Reference distance ``R0`` [km].
    """

    m0: Float[Array, ""] = eqx.field(converter=_scalar)
    f_a: Float[Array, ""] = eqx.field(converter=_scalar)
    f_b: Float[Array, ""] = eqx.field(converter=_scalar)
    eps_s: Float[Array, ""] = eqx.field(converter=_scalar)
    beta: Float[Array, ""] = eqx.field(converter=_scalar)
    rho: Float[Array, ""] = eqx.field(converter=_scalar)
    radiation: Float[Array, ""] = eqx.field(converter=_scalar)
    partition: Float[Array, ""] = eqx.field(converter=_scalar)
    free_surface: Float[Array, ""] = eqx.field(converter=_scalar)
    r_ref: Float[Array, ""] = eqx.field(converter=_scalar)

    def _rules(self) -> tuple[dict[str, Array], dict[str, Array]]:
        positive = {
            "m0": self.m0,
            "f_a": self.f_a,
            "f_b": self.f_b,
            "beta": self.beta,
            "rho": self.rho,
            "radiation": self.radiation,
            "partition": self.partition,
            "free_surface": self.free_surface,
            "r_ref": self.r_ref,
        }
        extra = {
            "eps_s": ~((self.eps_s >= 0) & (self.eps_s <= 1)),
            "f_a<=f_b": ~(self.f_a <= self.f_b),
        }
        return positive, extra

    def __check_init__(self) -> None:
        """Raise ``ValueError`` for a concrete field outside its range."""
        _check(*self._rules())

    def displacement(self, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Return ``E_s(f) = C M0 [(1 - eps) / (1 + (f/f_a)^2) + eps / (1 + (f/f_b)^2)]`` [m s] (E7).

        Parameters
        ----------
        f : Array of shape ``(freq,)``
            Frequencies [Hz].

        Returns
        -------
        Array of shape ``(freq,)``
            Displacement source spectrum [m s].
        """
        c = _constant_c(self.rho, self.beta, self.radiation, self.partition, self.free_surface, self.r_ref)
        shape = (1.0 - self.eps_s) / (1.0 + (f / self.f_a) ** 2) + self.eps_s / (1.0 + (f / self.f_b) ** 2)
        return _guard(c * self.m0 * shape, *self._rules())

    def duration_corner(self) -> Float[Array, ""]:
        """Return ``f_a`` [Hz], the corner of the source duration of E12."""
        return self.f_a


def brune_constant_from_reference() -> float:
    """Return ``c_B`` of eq (4), ``reference("boore2003_smsim.fc_constant").value`` (E6).

    Returns
    -------
    float
        The constant in Boore's units; raises ``UnverifiedReference`` until the registry leaf is VERIFIED.
    """
    return float(reference("boore2003_smsim.fc_constant").value)


def as00_corners(m: Float[Array, ""], table: Float[Array, "row col"]) -> tuple[Float[Array, ""], ...]:
    """Return ``(f_a, f_b, eps_s)`` of Table 3, AS00 rows, for moment magnitude ``m`` (E7).

    ``log10`` of each quantity is linear in ``m``: ``log10 q = intercept + slope (m - m_ref)`` with the coefficients of
    the high-magnitude branch for ``m >= m_branch`` and of the low-magnitude branch below it (layout in the module
    docstring). The caller loads ``table = reference("boore2003_smsim.table3_as00").value``.

    Parameters
    ----------
    m : scalar Array
        Moment magnitude [-].
    table : Array of shape ``(7, 3)``
        Coefficients (see the module docstring); rows 0 to 2 high branch, 3 to 5 low branch, row 6 branch magnitude.

    Returns
    -------
    tuple of 3 scalar Arrays
        ``f_a`` [Hz], ``f_b`` [Hz], ``eps_s`` [-].

    Raises
    ------
    ValueError
        If ``table`` does not have shape ``(7, 3)``.
    """
    if table.shape != (7, 3):
        raise ValueError(f"table must have shape (7, 3) (see module docstring), got {table.shape}")
    table = table.astype(m.dtype)
    high, low = table[:3], table[3:6]
    m_branch = table[6, 0]

    def log_q(rows: Array) -> Array:
        return rows[:, 0] + rows[:, 1] * (m - rows[:, 2])

    logs = jnp.where(m >= m_branch, log_q(high), log_q(low))
    q = jnp.power(jnp.asarray(10.0, m.dtype), logs)  # base of the paper's log10, structural
    return q[0], q[1], q[2]


def acceleration_source(src: AbstractSourceSpectrum, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
    """Return the acceleration source factor ``(2 pi f)^2 E_s(f)`` [m / s] (E7).

    Parameters
    ----------
    src : AbstractSourceSpectrum
        A source spectrum.
    f : Array of shape ``(freq,)``
        Frequencies [Hz].

    Returns
    -------
    Array of shape ``(freq,)``
        ``(2 pi f)^2 E_s(f)``.
    """
    return (2.0 * jnp.pi * f) ** 2 * src.displacement(f)
