# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Ground-motion duration of the stochastic point-source model: source term plus piecewise-linear path term.

Governing equations (contract phase-08 E12)
    ``T_gm = T_s + T_p(R)`` with ``T_s = c_s / f_c`` (``f_c`` the duration corner of the source: ``f_0`` for a
    single-corner source, ``f_a`` for a two-corner source) and ``T_p`` piecewise linear through the nodes
    ``(R_i, d_i)`` with slope ``slope_last`` beyond the last node. Below the first node ``T_p`` is held at ``d_1``
    (distances are non-negative and the first node sits at ``R = 0`` in every parameter set of the paper).
Source reading (mandatory step 0, lesson 6; Boore, D. M. 2003, Pure Appl. Geophys. 160, p. 644 and Table 4 on
p. 654, read from the PDF text layer ``contracts/verify08/pdf/boore2003.txt``)
    p. 644: "The ground-motion duration (Tgm) is the sum of the source duration, which is related to the inverse of
    a corner frequency (e.g., 0.5/fa for the AB95 and 1/fa for the Fea96 models in Tables 2 and 3) and a
    path-dependent duration. Empirical observations and theoretical simulations suggest that the path-dependent
    part of the duration can be represented by a connected series of straight-line segments."
    Table 4 (AS00): "Source duration: 0.5/fa", "Path duration: 0.05 R".
    Agreement with the contract: E12 is the paper's sum with the source term ``c_s / f_c`` and a path term that is a
    connected series of straight-line segments (one node at ``R = 0``, ``d = 0`` with slope 0.05 s/km reproduces
    Table 4). The paper does not state the behaviour below the first node or the slope above the last one for a
    multi-segment function (its Fig. 9 is a plot): the constant hold below the first node and the explicit
    ``slope_last`` are contract design decisions. The numbers 0.5, 1 and 0.05 are never typed here: ``c_s``, the
    nodes and the slope are fields supplied by the caller from the parameter-set leaf.
Design accuracy
    Exact arithmetic of a piecewise-linear function: round-off only (a few operations).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in every field and in ``r_km`` and ``fc``. Non-smooth: ``R`` at each duration node (kinks of
    the piecewise-linear function); the derivative there is one of the two one-sided slopes.
Invariants
    ``T_gm`` is continuous and non-decreasing in ``R`` when every segment slope and ``slope_last`` are non-negative.
Provenance behaviour
    Not applicable (a scalar function of the scenario).
Validity range
    ``c_s >= 0``, ``fc > 0``, ``R >= 0``; nodes strictly increasing with one duration per node (checked where the
    values are concrete; under a transformation the checks that need concrete values are skipped).
Known limitations
    Only the single-corner and two-corner source durations of Boore (2003) are represented (``c_s / f_c``); the
    paper's frequency-dependent duration remarks (p. 650) are not modelled.
"""

import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, Float

from eqhazard.stochastic._components import AbstractDuration

__all__ = ["BooreDuration"]


def _concrete(*values: Array) -> bool:
    """Return True when none of ``values`` is a JAX tracer (the value checks need numbers)."""
    return not any(isinstance(v, Tracer) for v in values)


class BooreDuration(AbstractDuration):
    """Ground-motion duration ``T_gm = c_s / f_c + T_p(R)`` (E12, Boore 2003 p. 644).

    Attributes
    ----------
    c_s : scalar Array
        Source-duration factor [-]; ``T_s = c_s / f_c``.
    r_nodes_km : Array of shape ``(node,)``
        Distances of the path-duration nodes [km], strictly increasing, ``node >= 1``.
    d_nodes_s : Array of shape ``(node,)``
        Path duration at each node [s].
    slope_last : scalar Array
        Slope of the path duration beyond the last node [s/km].
    """

    c_s: Float[Array, ""]
    r_nodes_km: Float[Array, " node"]
    d_nodes_s: Float[Array, " node"]
    slope_last: Float[Array, ""]

    def __check_init__(self) -> None:
        """Validate the fields that are concrete (E12 validity range)."""
        if self.r_nodes_km.shape != self.d_nodes_s.shape or self.r_nodes_km.ndim != 1 or self.r_nodes_km.size < 1:
            raise ValueError(
                f"r_nodes_km and d_nodes_s must be 1-D of equal length >= 1, got {self.r_nodes_km.shape} "
                f"and {self.d_nodes_s.shape}"
            )
        if _concrete(self.r_nodes_km) and not bool(jnp.all(jnp.diff(self.r_nodes_km) > 0)):
            raise ValueError("r_nodes_km must be strictly increasing")
        if _concrete(self.c_s) and not bool(self.c_s >= 0):
            raise ValueError(f"c_s must be non-negative, got {float(self.c_s)}")

    def path_duration(self, r_km: Float[Array, ""]) -> Float[Array, ""]:
        """Return the path-dependent duration ``T_p(R)`` [s] (piecewise linear, E12).

        Parameters
        ----------
        r_km : scalar Array
            Distance [km], ``>= 0``.

        Returns
        -------
        scalar Array
            ``d_i + (d_{i+1} - d_i) (R - R_i) / (R_{i+1} - R_i)`` between nodes ``i`` and ``i + 1``; ``d_1`` below
            the first node; ``d_n + slope_last (R - R_n)`` beyond the last node.
        """
        r = jnp.asarray(r_km, dtype=self.d_nodes_s.dtype)
        xs, ys = self.r_nodes_km, self.d_nodes_s
        n = xs.shape[0]
        if n == 1:
            inside = ys[0]
        else:
            i = jnp.clip(jnp.searchsorted(xs, r, side="right") - 1, 0, n - 2)
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
            w = jnp.clip((r - x0) / (x1 - x0), 0.0, 1.0)
            inside = y0 + (y1 - y0) * w
        return inside + self.slope_last * jnp.maximum(r - xs[-1], 0.0)

    def __call__(self, fc: Float[Array, ""], r_km: Float[Array, ""]) -> Float[Array, ""]:
        """Return ``T_gm = c_s / f_c + T_p(R)`` [s] (E12).

        Parameters
        ----------
        fc : scalar Array
            Duration corner frequency of the source [Hz], ``> 0`` (``duration_corner()`` of the source).
        r_km : scalar Array
            Distance [km], ``>= 0``.

        Returns
        -------
        scalar Array
            Ground-motion duration [s].
        """
        return self.c_s / jnp.asarray(fc, dtype=self.c_s.dtype) + self.path_duration(r_km)
