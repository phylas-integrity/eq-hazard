# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Planar fault source with floating ruptures (contract phase-04 E17 and E18; the geometry is E1).

Governing equations
    E17 (floating rupture dimensions). For magnitude bin ``m_i``: ``A_i`` is the median area ``msr.area(m_i, rake)``
    [km^2], ``rho = L / W`` the aspect ratio, ``W_i = min(sqrt(A_i / rho), W_F)`` and
    ``L_i = min(A_i / W_i, L_F)``. Unsaturated (``A_i / W_i <= L_F``): ``L_i W_i = A_i``. Saturated: ``L_i = L_F`` and
    ``L_F W_i < A_i``; the bin is flagged in ``FloatingLayout.saturated``.
    E18 (positions and counts). Gaps ``g_a = L_F - L_i >= 0`` and ``g_d = W_F - W_i >= 0``. Counts
    ``n_a = where(g_a > 0, ceil(g_a / Delta_s) + 1, 1)`` and ``n_d = where(g_d > 0, ceil(g_d / Delta_d) + 1, 1)``
    (the quotient is the IEEE-rounded division in the working dtype, then ``ceil``). Offsets
    ``o_k = g_a (k / (n_a - 1))`` for ``k < n_a`` (``o_0 = 0`` and ``o_{n_a - 1} = g_a`` exactly) and
    ``q_j = g_d (j / (n_d - 1))``. Rupture ``(i, k, j)`` has ``P0 = (x0_F, y0_F) + o_k s_h + q_j cos(delta) d_h``,
    ``Ztor = Ztor_F + q_j sin(delta)``, dimensions ``L_i`` and ``W_i``, the strike, dip and rake of the fault, and the
    rate ``r_i / (n_a n_d)`` (``r_i`` the MFD rate of the bin). The slot index is ``(i, k, j)`` in a static grid of
    shape ``(magnitude, max_along, max_down)``, flattened in that order; ``mask = (k < n_a_i) & (j < n_d_i)``.
    The spacing ``g_a / (n_a - 1)`` is at most ``Delta_s`` (and likewise down dip).
Design accuracy
    Round-off only: a handful of operations on lengths of size ``L_F`` or ``W_F`` (``n_ops`` 8 in the checker).
    Counts are exact integers; they are discontinuous where ``g / Delta`` crosses an integer.
AD modes and non-smooth points
    ``{"jvp", "vjp"}`` in every array field; there is no loop and no implicit solve. Non-smooth: the E17 ``min``
    switches (``sqrt(A / rho) = W_F`` and ``A / W = L_F``), the count jumps of E18 (``ceil``; the derivative of the
    counts is 0 and the offsets are differentiated at fixed counts), every distance non-smooth point of
    ``eqhazard.source.distances`` and the MFD bin edges.
Invariants
    ``distance_ordering`` and ``rupture_floating`` (``eqhazard.testing.invariants``).
Provenance behaviour
    Not applicable: ruptures are not motions.
Validity range
    ``L_F, W_F > 0``, ``rho > 0``, ``Delta_s, Delta_d > 0``; ``n_a <= max_along`` and ``n_d <= max_down`` (both
    numbers are in the error message). Concrete inputs raise ``ValueError`` at construction; traced inputs raise
    through ``eqx.error_if`` when the ruptures are built.
Known limitations
    Local Cartesian km frame. Only one fault plane; the rake is the same for every bin. The area standard deviation
    of the magnitude scaling is not used (median area).
"""

import dataclasses
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Bool, Float, Int

from eqhazard.core.interfaces import (
    AbstractMagnitudeScaling,
    AbstractMFD,
    AbstractSource,
    ModelEntry,
    ModelMetadata,
    RuptureSet,
)
from eqhazard.source.geometry import plane_frame
from eqhazard.source.rupture import make_rupture_set

__all__ = ["ENTRIES", "REFERENCE_KEYS", "FloatingLayout", "PlanarFaultSource"]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FloatingLayout:
    """Final. Per-magnitude-bin floating layout (E17, E18); a registered pytree.

    Parameters
    ----------
    length, width : Array of shape ``(magnitude,)``
        ``L_i`` and ``W_i`` [km].
    n_along, n_down : Array of int, shape ``(magnitude,)``
        ``n_a`` and ``n_d`` (number of positions along strike and down dip).
    saturated : Array of bool, shape ``(magnitude,)``
        True where ``A_i / W_i > L_F`` (length saturated, area not conserved).
    """

    length: Float[Array, " magnitude"]
    width: Float[Array, " magnitude"]
    n_along: Int[Array, " magnitude"]
    n_down: Int[Array, " magnitude"]
    saturated: Bool[Array, " magnitude"]


def _concrete(*xs: Any) -> bool:
    return not any(isinstance(x, Tracer) for x in jax.tree_util.tree_leaves(xs))


class PlanarFaultSource(AbstractSource):
    """Final. One planar fault whose ruptures float over the fault plane (E17, E18).

    Parameters
    ----------
    x0, y0 : scalar Array
        Start of the top edge of the fault in the local frame [km] (E1).
    strike, dip, rake : scalar Array
        Degrees; strike clockwise from north, dip in (0, 90].
    ztor : scalar Array
        Depth of the top edge [km].
    length, width : scalar Array
        Fault dimensions ``L_F`` along strike and ``W_F`` down dip [km].
    mfd : AbstractMFD
        Magnitude-frequency distribution of the fault.
    msr : AbstractMagnitudeScaling
        Magnitude scaling; only its median ``area`` is used.
    m_bins : Array of shape ``(magnitude,)``
        Magnitude bin centres, in the bin units of ``mfd``.
    aspect_ratio : scalar Array
        ``rho = L / W`` of the ruptures (no default).
    spacing_along, spacing_down : scalar Array
        ``Delta_s`` and ``Delta_d``, the maximum spacing of rupture positions [km] (no defaults).
    max_along, max_down : int
        Static capacities of the position grid; ``n_a <= max_along`` and ``n_d <= max_down``.

    Notes
    -----
    E17 and E18 of the module docstring. ``ruptures()`` has capacity ``magnitude * max_along * max_down``; padded
    slots have rate 0 and the geometry of slot 0 (finite). Every array field is differentiable (``jvp``, ``vjp``).
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key="source.fault.planar",
        name="Planar fault with floating ruptures",
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "E17 min switches: sqrt(A / rho) = W_F and A / W = L_F",
            "E18 count jumps where g / Delta crosses an integer (ceil)",
            "distance kinks of eqhazard.source.distances (Rjb, Ry0 at u in {0, L}, t in {0, W cos delta}; Rrup = 0)",
            "MFD bin edge at m_min, m_c or m_max",
        ),
        invariants=frozenset({"distance_ordering", "rupture_floating"}),
        family="source",
    )
    x0: Float[Array, ""]
    y0: Float[Array, ""]
    strike: Float[Array, ""]
    dip: Float[Array, ""]
    rake: Float[Array, ""]
    ztor: Float[Array, ""]
    length: Float[Array, ""]
    width: Float[Array, ""]
    mfd: AbstractMFD
    msr: AbstractMagnitudeScaling
    m_bins: Float[Array, " magnitude"]
    aspect_ratio: Float[Array, ""]
    spacing_along: Float[Array, ""]
    spacing_down: Float[Array, ""]
    max_along: int = eqx.field(static=True)
    max_down: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate dimensions and capacity (``ValueError`` for concrete values; traced values are checked later)."""
        positive = {
            "length": self.length,
            "width": self.width,
            "aspect_ratio": self.aspect_ratio,
            "spacing_along": self.spacing_along,
            "spacing_down": self.spacing_down,
        }
        if not _concrete(*positive.values()):
            return
        for name, value in positive.items():
            if not float(value) > 0.0:
                raise ValueError(f"PlanarFaultSource: {name} must be positive, got {float(value)}")
        if not _concrete(self):
            return
        lay = self.layout()
        n_a, n_d = int(jnp.max(lay.n_along)), int(jnp.max(lay.n_down))
        if n_a > self.max_along or n_d > self.max_down:
            raise ValueError(
                f"PlanarFaultSource capacity exceeded: n_a={n_a} (max_along={self.max_along}), "
                f"n_d={n_d} (max_down={self.max_down})"
            )

    def layout(self) -> FloatingLayout:
        """Return the E17 dimensions and E18 counts of every magnitude bin."""
        area, _ = self.msr.area(self.m_bins, self.rake)
        w_i = jnp.minimum(jnp.sqrt(area / self.aspect_ratio), self.width)
        ratio = area / w_i
        l_i = jnp.minimum(ratio, self.length)
        g_a, g_d = self.length - l_i, self.width - w_i
        n_a = jnp.where(g_a > 0, jnp.ceil(g_a / self.spacing_along) + 1, 1).astype(jnp.int32)
        n_d = jnp.where(g_d > 0, jnp.ceil(g_d / self.spacing_down) + 1, 1).astype(jnp.int32)
        return FloatingLayout(length=l_i, width=w_i, n_along=n_a, n_down=n_d, saturated=ratio > self.length)

    def ruptures(self) -> RuptureSet:
        """Return the floating ruptures of every magnitude bin (E18).

        Returns
        -------
        RuptureSet
            Capacity ``magnitude * max_along * max_down``, slot ``(i, k, j)`` flattened in that order. Padded slots
            have rate 0 and the geometry of slot 0.
        """
        lay = self.layout()
        n_a = eqx.error_if(
            lay.n_along,
            lay.n_along > self.max_along,
            f"PlanarFaultSource: n_a exceeds max_along={self.max_along}; raise max_along or the along-strike spacing",
        )
        n_d = eqx.error_if(
            lay.n_down,
            lay.n_down > self.max_down,
            f"PlanarFaultSource: n_d exceeds max_down={self.max_down}; raise max_down or the down-dip spacing",
        )
        dtype = lay.length.dtype
        g_a, g_d = self.length - lay.length, self.width - lay.width
        k = jnp.arange(self.max_along, dtype=dtype)
        j = jnp.arange(self.max_down, dtype=dtype)
        o = g_a[:, None] * (k[None, :] / jnp.maximum(n_a - 1, 1).astype(dtype)[:, None])  # (magnitude, along)
        q = g_d[:, None] * (j[None, :] / jnp.maximum(n_d - 1, 1).astype(dtype)[:, None])  # (magnitude, down)
        s, _, w = plane_frame(self.strike, self.dip)
        oo, qq = o[:, :, None], q[:, None, :]
        grid = (self.m_bins.shape[0], self.max_along, self.max_down)

        def flat(x: Array) -> Array:
            return jnp.broadcast_to(x, grid).reshape(-1)

        n_pos = (n_a * n_d).astype(dtype)
        mask = (jnp.arange(self.max_along)[None, :, None] < n_a[:, None, None]) & (
            jnp.arange(self.max_down)[None, None, :] < n_d[:, None, None]
        )
        rate = self.mfd.rates(self.m_bins) / n_pos
        return make_rupture_set(
            magnitude=flat(self.m_bins[:, None, None]),
            rake=flat(self.rake),
            dip=flat(self.dip),
            ztor=flat(self.ztor + qq * w[2]),
            width=flat(lay.width[:, None, None]),
            rate=flat(rate[:, None, None]),
            mask=flat(mask),
            strike=flat(self.strike),
            length=flat(lay.length[:, None, None]),
            x0=flat(self.x0 + oo * s[0] + qq * w[0]),
            y0=flat(self.y0 + oo * s[1] + qq * w[1]),
        )


def _design_fault(
    *,
    length: float,
    width: float,
    m_bins: tuple[float, ...],
    spacing_along: float,
    spacing_down: float,
    max_along: int,
    max_down: int,
    strike: float = 30.0,
    x0: float = 3.0,
    y0: float = -2.0,
    dip: float = 60.0,
    ztor: float = 1.5,
) -> PlanarFaultSource:
    """Return a synthetic planar fault (smoke cases; every number is a design value, not a published coefficient).

    The scaling is the user-supplied ``LogLinearScaling`` (aspect ratio 2) and the MFD a ``TruncatedGR`` whose bins
    tile ``[m_bins[0] - 1/4, m_bins[-1] + 1/4]``.
    """
    from eqhazard.source.mfd import TruncatedGR
    from eqhazard.source.msr import LogLinearScaling

    one = jnp.asarray(1.0)
    m = jnp.asarray(m_bins)
    half_bin = 0.25 * one
    return PlanarFaultSource(
        x0=x0 * one,
        y0=y0 * one,
        strike=strike * one,
        dip=dip * one,
        rake=90.0 * one,
        ztor=ztor * one,
        length=length * one,
        width=width * one,
        mfd=TruncatedGR(0.9 * one, m[0] - half_bin, m[-1] + half_bin, 0.2 * one, bin_width=0.5),
        msr=LogLinearScaling(-3.0 * one, 0.9 * one, 0.25 * one, 2.0 * one),
        m_bins=m,
        aspect_ratio=2.0 * one,
        spacing_along=spacing_along * one,
        spacing_down=spacing_down * one,
        max_along=max_along,
        max_down=max_down,
    )


def _exact_multiple_fault() -> PlanarFaultSource:
    """Return a fault whose gaps are exact integer multiples of the spacings (``g / Delta`` in exact arithmetic).

    A probe fault with a large plane gives the unsaturated ``L_i`` and ``W_i`` of the working dtype; the plane is then
    ``L_F = L_i + 3 Delta_s`` and ``W_F = W_i + 5 Delta_d`` with ``Delta`` powers of two (an exact floating-point
    sum when ``L_i`` and ``W_i`` stay in their binade), so ``n_a = 4`` and ``n_d = 6``.
    """
    probe = _design_fault(
        length=64.0, width=64.0, m_bins=(6.0,), spacing_along=64.0, spacing_down=64.0, max_along=2, max_down=2
    )
    lay = probe.layout()
    d_s, d_d = 0.5, 0.25  # powers of two
    return _design_fault(
        length=float(lay.length[0]) + 3 * d_s,
        width=float(lay.width[0]) + 5 * d_d,
        m_bins=(6.0,),
        spacing_along=d_s,
        spacing_down=d_d,
        max_along=4,
        max_down=6,
    )


def _floating_case() -> Any:
    from eqhazard.testing.invariants import FloatingCase, FloatingFault

    faults = {
        "unsaturated generic": _design_fault(
            length=40.0,
            width=20.0,
            m_bins=(5.0, 5.5, 6.0, 6.5),
            spacing_along=5.0,
            spacing_down=4.0,
            max_along=12,
            max_down=8,
        ),
        "exact multiples": _exact_multiple_fault(),
        "width-saturated": _design_fault(
            length=100.0,
            width=10.0,
            m_bins=(5.0, 5.5, 6.0, 6.5),
            spacing_along=5.0,
            spacing_down=4.0,
            max_along=24,
            max_down=8,
        ),
        "length-saturated": _design_fault(
            length=20.0,
            width=30.0,
            m_bins=(5.0, 5.5, 6.0, 6.5),
            spacing_along=5.0,
            spacing_down=4.0,
            max_along=10,
            max_down=12,
        ),
        "single position": _design_fault(
            length=20.0, width=15.0, m_bins=(7.0,), spacing_along=5.0, spacing_down=4.0, max_along=2, max_down=2
        ),
    }
    return FloatingCase(
        faults=tuple(
            FloatingFault(
                source=f,
                areas=f.msr.area(f.m_bins, f.rake)[0],
                bin_rates=f.mfd.rates(f.m_bins),
                label=label,
            )
            for label, f in faults.items()
        )
    )


def distance_smoke_case(rset: RuptureSet, sites: Float[Array, "site 2"]) -> Any:
    """Return the ``distance_ordering`` case of a rupture set seen from ``sites`` (shared by the source smoke cases).

    Scenario ``i * rupture + j`` is site ``i`` and rupture slot ``j``. ``above`` is rebuilt in NumPy from the plane
    coordinates (E2) and the surface projection of E5, independent of ``distances.py``; the reversed rupture is
    ``reverse_strike`` (E9 v). Imports are lazy: library modules never import ``eqhazard.testing`` at module level.
    """
    import numpy as np

    from eqhazard.source.distances import rupture_context
    from eqhazard.source.rupture import reverse_strike
    from eqhazard.testing.invariants import DistanceCase

    def contexts(rs: RuptureSet) -> Any:
        ctxs = [rupture_context(rs, sites[i]) for i in range(sites.shape[0])]
        return jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *ctxs)

    phi, delta = np.deg2rad(np.asarray(rset.strike, float)), np.deg2rad(np.asarray(rset.dip, float))
    sx, sy = np.asarray(sites[:, 0], float)[:, None], np.asarray(sites[:, 1], float)[:, None]
    dx, dy = sx - np.asarray(rset.x0, float), sy - np.asarray(rset.y0, float)
    u = dx * np.sin(phi) + dy * np.cos(phi)
    t = dx * np.cos(phi) - dy * np.sin(phi)
    above = (u >= 0) & (u <= np.asarray(rset.length, float)) & (t >= 0) & (t <= np.asarray(rset.width) * np.cos(delta))
    return DistanceCase(
        rupture=contexts(rset), above=jnp.asarray(above.reshape(-1)), reversed_rupture=contexts(reverse_strike(rset))
    )


def _distance_case() -> Any:
    """Return the fault ``distance_ordering`` smoke case: strike 90 deg, length 20 km, 16 sites in a 40 km box."""
    src = _design_fault(
        length=20.0,
        width=10.0,
        m_bins=(5.5, 6.0, 6.5),
        spacing_along=5.0,
        spacing_down=5.0,
        max_along=6,
        max_down=4,
        strike=90.0,
        dip=45.0,
        x0=-10.0,
        y0=0.0,
        ztor=1.0,
    )
    axis = jnp.asarray([-20.0, -5.0, 5.0, 20.0])  # 16 sites in a 40 km box, four of them over the projection
    return distance_smoke_case(src.ruptures(), jnp.stack(jnp.meshgrid(axis, axis), axis=-1).reshape(-1, 2))


def _smoke() -> dict[str, Any]:
    return {"distance_ordering": _distance_case(), "rupture_floating": _floating_case()}


def _planar_fault() -> PlanarFaultSource:
    # design values of a synthetic fault and its scaling law (not published numbers)
    return _design_fault(
        length=40.0,
        width=20.0,
        m_bins=(5.0, 5.5, 6.0, 6.5),
        spacing_along=5.0,
        spacing_down=4.0,
        max_along=12,
        max_down=8,
    )


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(PlanarFaultSource.metadata, factory=_planar_fault, smoke_case=_smoke),)

# entry key -> registry keys its factory reads (none: every number is a test design parameter)
REFERENCE_KEYS: dict[str, tuple[str, ...]] = {"source.fault.planar": ()}
