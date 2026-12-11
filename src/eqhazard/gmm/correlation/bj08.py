# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Baker and Jayaram (2008) inter-period correlation of ln SA residuals (contract phase-03 S14, 2.9).

Primary source (step 0). J. W. Baker and N. Jayaram, "Correlation of Spectral Acceleration Values from NGA Ground
Motion Models", Earthquake Spectra 24(1), 299-317, 2008; author PDF
https://www.jackwbaker.com/Publications/Baker_Jayaram_(2008)_Correlations,_EQ_Spectra.pdf (sha256
4f6c6c3cbfbe066ecb30969f191ca10f2ada73d5e094c8f1b168d98ffbddf6cc). The equations were read from 200 dpi page images
(the text layer loses the inequality glyphs) and are stored, double-entered, in registry leaf ``baker_jayaram2008``
(one row of 40 constants; the ``quote`` field is the eq. 6 branch text). Printed text, p. 303 (unnumbered)::

    C1 = 1 - cos( pi/2 - 0.366 ln( Tmax / max(Tmin, 0.109) ) )
    C2 = 1 - 0.105 ( 1 - 1/(1 + e^(100 Tmax - 5)) ) (Tmax - Tmin)/(Tmax - 0.0099)   if Tmax < 0.2
         0                                                                             otherwise
    C3 = C2 if Tmax < 0.109,  C1 otherwise

p. 304::

    C4 = C1 + 0.5 ( sqrt(C3) - C3 ) ( 1 + cos( pi Tmin / 0.109 ) )                                    (5)

"where Tmin = min{T1, T2} and Tmax = max{T1, T2}. The predicted correlation coefficient is then given by"
(pp. 304 to 305)::

    if Tmax < 0.109 rho = C2 ; else if Tmin > 0.109 rho = C1 ; else if Tmax < 0.2 rho = min(C2, C4) ; else rho = C4 (6)

"The equation is valid when T1 and T2 are between 0.01 and 10 seconds." (p. 305) and "The positive definiteness of
predictions from Equation 6 has been verified." (p. 307). Every number above is a registry constant read through
``load_constants``; none is typed in this module.

Governing equations
    Eqs. 5 and 6 above, with ``rho(T1, T2) = rho(T2, T1)`` by construction (``Tmin`` and ``Tmax`` only). Case
    inequalities are strict, as printed. The printed chain is an if / else-if ladder, so ``Tmin = 0.109`` exactly
    with ``Tmax >= 0.109`` falls to the third and fourth rungs (the registry notes call it "undefined" because the
    first two rungs are strict); there ``cos(pi Tmin / 0.109) = -1`` makes ``C4 = C1``, so the value is continuous
    across the point.
Design accuracy
    Round-off only: one exponential, one logarithm, one square root, two cosines and a few products. The diagonal
    ``rho(T, T)`` equals 1 to round-off (``C2`` gives exactly 1; ``C1`` gives ``1 - cos(pi/2)``), and the matrix is
    positive definite with a margin that shrinks with the period grid (measured, contract 5.6). No regularization
    (R11): a negative eigenvalue beyond round-off would be reported, never repaired.
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in ``t1`` and ``t2``. Non-smooth (S14): (i) the case boundaries ``Tmax = 0.109``,
    ``Tmin = 0.109``, ``Tmax = 0.2`` of eq. 6 and the ``max(Tmin, 0.109)`` hinge of ``C1`` and the ``C2`` and
    ``C3`` cutoffs; (ii) ``T1 = T2`` (``min`` and ``max``); (iii) the ``min(C2, C4)`` switch curve inside the
    third case (a curve in the ``(Tmin, Tmax)`` plane, not a case boundary); (iv) ``sqrt(C3)`` where ``C3 = C1 = 0``,
    i.e. where the cosine argument of ``C1`` reaches zero; (v) the ``C2`` exponential, whose argument is clamped in
    the branch where ``C2`` is not used (S6(d)), so no overflow reaches the gradient.
Invariants
    ``covariance_psd`` (the matrix over a log-spaced period grid is exactly symmetric and positive semidefinite to
    round-off).
Provenance behaviour
    No Motion is produced or consumed.
Validity range
    ``T1`` and ``T2`` between ``valid_period_min`` and ``valid_period_max`` of the leaf (p. 305). A concrete period
    outside raises ``ValueError``; a traced one raises through ``eqx.error_if``. The paper warns against
    extrapolation.
Known limitations
    Only eq. 6 is implemented. Eq. 7 (orthogonal components at one period) and eq. 8 (their product with eq. 6)
    are stored in the leaf but are out of scope here (contract R12 scope: mainshock, one component).
"""

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.core.interfaces import AbstractCorrelationModel, ModelEntry, ModelMetadata, ValidityRange
from eqhazard.gmm.base import load_constants, safe_exp

__all__ = ["CONSTANTS", "ENTRIES", "REFERENCE_KEYS", "BakerJayaram2008"]

REFERENCE_KEYS: tuple[str, ...] = ("baker_jayaram2008",)

# Column names of the ``# columns:`` header line of the leaf, copied verbatim (the loader compares them exactly).
CONSTANTS: tuple[str, ...] = (
    "c1_one_lead",
    "c1_pi_numerator",
    "c1_pi_divisor",
    "c1_ln_coef",
    "c1_tmin_floor",
    "c2_one_lead",
    "c2_coef",
    "c2_inner_one",
    "c2_logistic_one",
    "c2_logistic_rate",
    "c2_logistic_offset",
    "c2_denom_offset",
    "c2_tmax_cutoff",
    "c2_otherwise_value",
    "c3_tmax_cutoff",
    "c4_half",
    "c4_sqrt_exponent",
    "c4_one",
    "c4_pi",
    "c4_period_divisor",
    "eq6_tmax_cutoff_c2",
    "eq6_tmin_cutoff_c1",
    "eq6_tmax_cutoff_min",
    "valid_period_min",
    "valid_period_max",
    "eq3_half",
    "eq3_num_one",
    "eq3_den_one",
    "eq4_half_emp",
    "eq4_num_one_emp",
    "eq4_den_one_emp",
    "eq4_half_pred",
    "eq4_num_one_pred",
    "eq4_den_one_pred",
    "eq4_square_exponent",
    "eq7_intercept",
    "eq7_ln_coef",
    "eq8_intercept",
    "eq8_ln_coef",
    "eq8_sqrt_exponent",
)

_KEY = "gmm.correlation.bj08"


def _validity() -> tuple[ValidityRange, ...]:
    """Return the period validity row from the leaf, or ``()`` while the leaf is not VERIFIED (R2)."""
    from eqhazard.testing.provenance import UnverifiedReference

    try:
        c = load_constants(REFERENCE_KEYS[0], CONSTANTS)
    except UnverifiedReference:
        return ()
    return (ValidityRange("period", c["valid_period_min"], c["valid_period_max"], "s"),)


class BakerJayaram2008(AbstractCorrelationModel):
    """Final. Baker and Jayaram (2008) correlation of ln SA residuals between two periods (eqs. 5 and 6).

    Parameters
    ----------
    values : tuple of float
        The 40 constants of leaf ``baker_jayaram2008`` in the order of ``CONSTANTS``; build with ``from_registry``.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=_KEY,
        name="Baker and Jayaram (2008) inter-period correlation",
        references=("10.1193/1.2857544",),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "eq. 6 case boundaries Tmax = eq6_tmax_cutoff_c2, Tmin = eq6_tmin_cutoff_c1, Tmax = eq6_tmax_cutoff_min",
            "max(Tmin, c1_tmin_floor) hinge of C1; C2 cutoff Tmax = c2_tmax_cutoff; C3 cutoff Tmax = c3_tmax_cutoff",
            "T1 = T2 (min and max)",
            "min(C2, C4) switch curve inside the third case (a curve in the Tmin, Tmax plane)",
            "sqrt(C3) where C3 = C1 = 0 (cosine argument of C1 reaches zero)",
            "C2 exponential e^(c2_logistic_rate Tmax + c2_logistic_offset), clamped where C2 is not used",
        ),
        invariants=frozenset({"covariance_psd"}),
        validity=_validity(),
        family="correlation",
        reference_keys=REFERENCE_KEYS,
    )

    values: tuple[float, ...] = eqx.field(static=True)

    @classmethod
    def from_registry(cls) -> "BakerJayaram2008":
        """Build the model from the VERIFIED leaf ``baker_jayaram2008`` (R1: the only production constructor)."""
        constants = load_constants(REFERENCE_KEYS[0], CONSTANTS)
        return cls(values=tuple(constants[name] for name in CONSTANTS))

    def _constants(self) -> dict[str, float]:
        return dict(zip(CONSTANTS, self.values, strict=True))

    def _checked(self, t: Float[Array, "..."]) -> Float[Array, "..."]:
        """Return ``t`` after the validity check of p. 305 (NaN counts as outside): ValueError or ``eqx.error_if``."""
        k = self._constants()
        lo, hi = k["valid_period_min"], k["valid_period_max"]
        bad = ~((t >= lo) & (t <= hi))
        message = f"{_KEY}: period outside [{lo}, {hi}] s (Baker and Jayaram 2008, p. 305)"
        if isinstance(t, Tracer):
            return eqx.error_if(t, bad, message)
        if bool(jnp.any(bad)):
            raise ValueError(message)
        return t

    def _cases(
        self, tmin: Float[Array, "..."], tmax: Float[Array, "..."]
    ) -> tuple[Float[Array, "..."], Float[Array, "..."], Float[Array, "..."], Float[Array, "..."]]:
        """Return ``(C1, C2, C3, C4)`` of the printed text and eq. 5 for ``Tmin <= Tmax``."""
        k = self._constants()
        angle = k["c1_pi_numerator"] / k["c1_pi_divisor"] + k["c1_ln_coef"] * jnp.log(
            tmax / jnp.maximum(tmin, k["c1_tmin_floor"])
        )
        c1 = k["c1_one_lead"] - jnp.cos(angle)
        # S6(d): the exponent reaches 995 at the upper validity limit, where C2 is not used; it is clamped there
        c2_used = tmax < k["c2_tmax_cutoff"]
        logistic = k["c2_logistic_one"] / (
            k["c2_logistic_one"] + safe_exp(k["c2_logistic_rate"] * tmax + k["c2_logistic_offset"], where=c2_used)
        )
        c2_live = k["c2_one_lead"] + k["c2_coef"] * (k["c2_inner_one"] - logistic) * (
            (tmax - tmin) / (tmax + k["c2_denom_offset"])
        )
        c2 = jnp.where(c2_used, c2_live, k["c2_otherwise_value"])
        c3 = jnp.where(tmax < k["c3_tmax_cutoff"], c2, c1)
        # S6(c): the radical has an infinite derivative at C3 = 0 (declared kink); no gradient flows through that lane
        positive = c3 > 0.0
        root = jnp.where(
            positive, jnp.power(jnp.where(positive, c3, jnp.ones_like(c3)), k["c4_sqrt_exponent"]), jnp.zeros_like(c3)
        )
        c4 = c1 + k["c4_half"] * (root - c3) * (k["c4_one"] + jnp.cos(k["c4_pi"] * tmin / k["c4_period_divisor"]))
        return c1, c2, c3, c4

    def rho(self, t1: Float[Array, "..."], t2: Float[Array, "..."]) -> Float[Array, "..."]:
        """Return the correlation of ln SA residuals at periods ``t1`` and ``t2`` (eq. 6).

        Parameters
        ----------
        t1, t2 : Array
            Periods [s]; broadcast against each other.

        Returns
        -------
        Array
            Correlation in ``[-1, 1]`` with the broadcast shape, symmetric in ``(t1, t2)`` bitwise.
        """
        k = self._constants()
        t1, t2 = self._checked(jnp.asarray(t1)), self._checked(jnp.asarray(t2))
        tmin, tmax = jnp.minimum(t1, t2), jnp.maximum(t1, t2)
        c1, c2, _, c4 = self._cases(tmin, tmax)
        return jnp.where(
            tmax < k["eq6_tmax_cutoff_c2"],
            c2,
            jnp.where(
                tmin > k["eq6_tmin_cutoff_c1"],
                c1,
                jnp.where(tmax < k["eq6_tmax_cutoff_min"], jnp.minimum(c2, c4), c4),
            ),
        )

    def kinks(self, t1: Float[Array, "..."], t2: Float[Array, "..."]) -> dict[str, Float[Array, "..."]]:
        """Return the signed distance [s] from ``(t1, t2)`` to each declared non-smooth point (S14).

        Keys: ``tmax_eq6_c2``, ``tmin_eq6_c1``, ``tmax_eq6_min`` (eq. 6 case boundaries), ``tmax_c2_cutoff``,
        ``tmax_c3_cutoff``, ``tmin_floor`` (cutoffs of ``C2``, ``C3`` and the ``max(Tmin, .)`` hinge of ``C1``),
        ``tie`` (``t1 - t2``), ``switch_curve`` (``Tmax`` minus the ``Tmax`` where ``C2 = C4`` at this ``Tmin``,
        found by ``2**6`` bisection halvings, a design choice) and ``sqrt_kink`` (``Tmax`` minus the ``Tmax`` where
        ``C3 = C1 = 0``). The last two are ``+inf`` where the point does not exist for this ``Tmin``.
        """
        k = self._constants()
        t1, t2 = jnp.asarray(t1), jnp.asarray(t2)
        tmin, tmax = jnp.minimum(t1, t2), jnp.maximum(t1, t2)
        lo0 = jnp.full_like(tmax, k["eq6_tmax_cutoff_c2"])
        hi0 = jnp.full_like(tmax, jnp.nextafter(k["eq6_tmax_cutoff_min"], 0.0))

        def gap(x: Float[Array, "..."]) -> Float[Array, "..."]:
            _, c2, _, c4 = self._cases(tmin, x)
            return c2 - c4

        g_lo = gap(lo0)
        has_root = (g_lo * gap(hi0) < 0.0) & (tmin <= k["eq6_tmin_cutoff_c1"])

        def halve(_: Any, ab: tuple[Array, Array]) -> tuple[Array, Array]:
            lo, hi = ab
            mid = 0.5 * (lo + hi)
            left = gap(lo) * gap(mid) <= 0.0
            return jnp.where(left, lo, mid), jnp.where(left, mid, hi)

        lo, hi = jax.lax.fori_loop(0, 2**6, halve, (lo0, hi0))
        root = 0.5 * (lo + hi)
        sqrt_at = k["c1_tmin_floor"] * jnp.exp(-(k["c1_pi_numerator"] / k["c1_pi_divisor"]) / k["c1_ln_coef"])
        inf = jnp.full_like(tmax, jnp.inf)
        return {
            "tmax_eq6_c2": tmax - k["eq6_tmax_cutoff_c2"],
            "tmin_eq6_c1": tmin - k["eq6_tmin_cutoff_c1"],
            "tmax_eq6_min": tmax - k["eq6_tmax_cutoff_min"],
            "tmax_c2_cutoff": tmax - k["c2_tmax_cutoff"],
            "tmax_c3_cutoff": tmax - k["c3_tmax_cutoff"],
            "tmin_floor": tmin - k["c1_tmin_floor"],
            "tie": t1 - t2,
            "switch_curve": jnp.where(has_root, tmax - root, inf),
            "sqrt_kink": jnp.where(tmin <= k["eq6_tmin_cutoff_c1"], tmax - sqrt_at, inf),
        }

    def matrix(self, periods: Float[Array, " period"]) -> Float[Array, "period period"]:
        """Return the correlation matrix ``R[i, j] = rho(T_i, T_j)`` (no regularization, R11).

        Parameters
        ----------
        periods : Array of shape ``(period,)``
            Periods [s].

        Returns
        -------
        Array of shape ``(period, period)``
            Symmetric by construction; positive semidefinite on the validated grids (verified, not enforced).
        """
        periods = jnp.asarray(periods)
        return self.rho(periods[:, None], periods[None, :])


def _smoke_case() -> dict[str, Any]:
    """Return the ``covariance_psd`` case: the matrix on a log-spaced grid over the validity range."""
    c = load_constants(REFERENCE_KEYS[0], CONSTANTS)
    n_grid = 2**6  # design choice: a power-of-two grid, coarser than the 100-period verification grid
    grid = np.geomspace(c["valid_period_min"], c["valid_period_max"], n_grid)
    return {"covariance_psd": BakerJayaram2008.from_registry().matrix(jnp.asarray(grid))}


ENTRIES: tuple[ModelEntry, ...] = (
    ModelEntry(BakerJayaram2008.metadata, factory=BakerJayaram2008.from_registry, smoke_case=_smoke_case),
)
