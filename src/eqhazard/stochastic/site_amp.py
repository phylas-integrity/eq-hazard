# why: third-party typing gap (jax.numpy and equinox stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Site effect of the stochastic point-source model: amplification and diminution (Boore 2003).

Governing equations (contract phase-08 E10; paper equation numbers)
    Eq (10): ``G(f) = A(f) D(f)``; ``E10`` evaluates ``D(f) = D_fmax(f) exp(-pi kappa0 f)`` (eqs 19 and 20) and takes
    ``A(f)`` from a tabulated amplification (``TabulatedAmplification``, ``DiminutionSite``).
Source reading (mandatory step 0, lesson 6). Boore, D. M. (2003), Pure Appl. Geophys. 160, 635-676, read from the
rendered pages 647 to 650 (``contracts/verify08/pdf/boore2003.pdf``, PDF pages 12 to 15; the rendered page is
authoritative over the text layer, which garbles the symbols). Quoted lines relied on:
    p. 647: "I find it convenient to separate the amplification (A(f)) and attenuation (D(f)), as follows:
    G(f) = A(f) D(f)   (10)".
    p. 650: "For application, it is convenient to approximate the amplification by a series of connected line
    segments; these are also shown in Figure 11."
    p. 650: "Two filters are in common use: the fmax filter  D(f) = [1 + (f/fmax)^8]^(-1/2)   (19)  (HANKS, 1982;
    BOORE, 1983), and the kappa_0 filter  D(f) = exp(-pi kappa_0 f)   (20)  (ANDERSON and HOUGH, 1984). Of course,
    both filters can be combined in an application."
    Fig. 11 caption (rendered p. 649): "The segmented-line function used in the stochastic method is given by lines
    joining the plus symbols. (Adapted from BOORE and JOYNER, 1997.)"; both axes of the figure are logarithmic
    (frequency 1e-2 to 1e2 Hz, amplification 1 to 5) and the segments are straight lines in that display.
Agreement with the contract. E10 agrees with eqs (10), (19), (20): exponent 8 and power -1/2 are the quoted structure
of eq (19) and are not parameters. Interpolation space: the paper does not state it in words; the rendered Fig. 11
draws the segments straight on log-log axes, which is the evidence for linear interpolation in ``(ln f, ln A)``
(contract R14, E10). The nodes of the generic-rock amplification are in Boore and Joyner (1997), which is not
available locally (contract section 8): the segment nodes and the ``V_s30`` of generic rock are NOT quoted here, and
``generic_rock_from_reference`` reads the table of the registry leaf ``boore_joyner1997.generic_rock`` (paper Table 3).
Beyond the end nodes the amplification is held constant (contract E10; the paper's figure shows no extrapolation).
Design accuracy
    Closed form; round-off only (``gamma_n`` with ``n`` a few tens, ``assert_roundoff``).
AD modes and non-smooth points
    ``jvp`` and ``vjp`` in ``amp``, ``kappa0`` and ``f_max`` (finite or infinite). Non-smooth: ``f`` at a node and at
    the end nodes (kinks of the piecewise log-log line; ``f`` is not a parameter of the site models).
Invariants
    ``A(f_i) = A_i``; ``A`` at the geometric mean of two adjacent nodes is the geometric mean of their amplifications;
    ``D(0) = 1``; ``0 < D <= 1``; ``D`` is monotonically non-increasing in ``f``.
Provenance behaviour
    Arrays only; carries no ``Motion``.
Validity range
    Node frequencies positive and strictly increasing, at least two nodes, amplifications positive, ``kappa0 >= 0``,
    ``f_max > 0`` (``jnp.inf`` disables eq (19)); checked at construction where the values are concrete.
Known limitations
    No nonlinear site response (the paper computes rock motions linearly). ``A`` is relative to the source, as in
    the paper's reference conditions for ``A`` and ``D``.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.typing import DTypeLike
from jaxtyping import Array, Float

from eqhazard.stochastic._components import AbstractSite

__all__ = ["DiminutionSite", "TabulatedAmplification", "generic_rock_from_reference", "unit_amplification"]

_UNIT_NODE_FREQS = (1.0, 2.0)  # structural: two distinct positive nodes; the amplification is 1 at both


def _concrete(x: Array) -> np.ndarray | None:
    """Return ``x`` as NumPy if it is concrete, else ``None`` (a traced value cannot be checked statically)."""
    return None if isinstance(x, Tracer) else np.asarray(x)


class TabulatedAmplification(eqx.Module):
    """Final. Amplification ``A(f)`` tabulated at nodes ``(f_i, A_i)``, linear in ``(ln f, ln A)`` between them.

    Constant beyond the first and last node; ``f = 0`` maps to the first node value (no logarithm of 0).

    Parameters
    ----------
    freq : Array of shape ``(node,)``
        Node frequencies [Hz], positive and strictly increasing, at least two.
    amp : Array of shape ``(node,)``
        Node amplifications, dimensionless, positive.
    """

    freq: Float[Array, " node"]
    amp: Float[Array, " node"]

    def __check_init__(self) -> None:
        """Reject mismatched, too short, non-positive or non-increasing tables.

        Raises
        ------
        ValueError
            If fewer than two nodes, the shapes differ, a frequency or amplification is not positive, or the
            frequencies are not strictly increasing (checked when the values are concrete).
        """
        if self.freq.shape != self.amp.shape or self.freq.ndim != 1:
            raise ValueError(f"freq and amp must be 1-D of equal length, got {self.freq.shape} and {self.amp.shape}")
        if self.freq.shape[0] < 2:
            raise ValueError("a tabulated amplification needs at least two nodes")
        f, a = _concrete(self.freq), _concrete(self.amp)
        if f is not None and (np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
            raise ValueError(f"node frequencies must be positive and strictly increasing, got {f.tolist()}")
        if a is not None and np.any(a <= 0.0):
            raise ValueError(f"node amplifications must be positive, got {a.tolist()}")

    def __call__(self, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Evaluate ``A(f)``.

        Parameters
        ----------
        f : Array of shape ``(freq,)``
            Frequencies [Hz], ``f >= 0``.

        Returns
        -------
        Array of shape ``(freq,)``
            Dimensionless amplification.

        Notes
        -----
        ``searchsorted`` on the static-shape nodes; the query is clipped to the node range in ``ln f`` (constant
        extension) and ``jnp.where(f > 0, ln f, ln f_1)`` keeps both branches finite at ``f = 0``.
        """
        ln_nodes, ln_amp = jnp.log(self.freq), jnp.log(self.amp)
        lf = jnp.log(jnp.where(f > 0.0, f, self.freq[0]))
        lf = jnp.clip(lf, ln_nodes[0], ln_nodes[-1])
        i = jnp.clip(jnp.searchsorted(ln_nodes, lf, side="right") - 1, 0, ln_nodes.shape[0] - 2)
        w = (lf - ln_nodes[i]) / (ln_nodes[i + 1] - ln_nodes[i])
        return jnp.exp(ln_amp[i] + w * (ln_amp[i + 1] - ln_amp[i]))


def unit_amplification(dtype: DTypeLike) -> TabulatedAmplification:
    """Return an amplification that is 1 at every frequency (two nodes, tests and smoke cases).

    Parameters
    ----------
    dtype : dtype-like
        Floating dtype of the node arrays.

    Returns
    -------
    TabulatedAmplification
        Nodes at 1 and 2 Hz (structural placeholders), amplification 1 at both; constant beyond, so ``A(f) = 1``.
    """
    return TabulatedAmplification(
        freq=jnp.asarray(_UNIT_NODE_FREQS, dtype),
        amp=jnp.ones((len(_UNIT_NODE_FREQS),), dtype),
    )


class DiminutionSite(AbstractSite):
    """Final. Site factor ``G(f) = A(f) D_fmax(f) exp(-pi kappa0 f)`` of eqs (10), (19) and (20).

    ``D_fmax(f) = [1 + (f / f_max)^8]^(-1/2)``; the exponent 8 and the power -1/2 are the quoted structure of eq (19),
    not parameters.

    Parameters
    ----------
    amplification : TabulatedAmplification
        ``A(f)``.
    kappa0 : Array of shape ``()``
        ``kappa_0`` of eq (20) [s], ``>= 0``.
    f_max : Array of shape ``()``
        ``f_max`` of eq (19) [Hz], positive; ``jnp.inf`` disables the filter.
    """

    amplification: TabulatedAmplification
    kappa0: Float[Array, ""]
    f_max: Float[Array, ""]

    def __check_init__(self) -> None:
        """Reject a negative ``kappa0`` and a non-positive ``f_max`` (checked when the values are concrete).

        Raises
        ------
        ValueError
            If ``kappa0 < 0`` or ``f_max <= 0``.
        """
        k, fm = _concrete(self.kappa0), _concrete(self.f_max)
        if k is not None and not k >= 0.0:
            raise ValueError(f"kappa0 must be non-negative, got {float(k)}")
        if fm is not None and not fm > 0.0:
            raise ValueError(f"f_max must be positive (inf disables the filter), got {float(fm)}")

    def __call__(self, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Evaluate ``G(f)``.

        Parameters
        ----------
        f : Array of shape ``(freq,)``
            Frequencies [Hz], ``f >= 0``.

        Returns
        -------
        Array of shape ``(freq,)``
            Dimensionless ``G(f)``.

        Notes
        -----
        The ratio ``f / f_max`` is formed through ``jnp.where`` on ``isfinite(f_max)`` so that ``f_max = inf``
        gives ``D_fmax = 1`` and a zero (not NaN) derivative in ``f_max``.
        """
        finite = jnp.isfinite(self.f_max)
        ratio = jnp.where(finite, f / jnp.where(finite, self.f_max, jnp.ones_like(self.f_max)), jnp.zeros_like(f))
        d_fmax = (1.0 + ratio**8) ** -0.5
        return self.amplification(f) * d_fmax * jnp.exp(-jnp.pi * self.kappa0 * f)


def generic_rock_from_reference() -> TabulatedAmplification:
    """Return the Boore and Joyner (1997) generic-rock amplification from the leaf ``boore_joyner1997.generic_rock``.

    Returns
    -------
    TabulatedAmplification
        Nodes from the first column (Hz) and amplification from the second column of the registry table.

    Raises
    ------
    UnverifiedReference
        While the key is UNVERIFIED (it blocks the criteria that read it).
    ValueError
        If the registry table does not have exactly two columns.
    """
    from eqhazard.testing import provenance  # lazy: library modules never import testing at module level

    table = np.asarray(provenance.reference("boore_joyner1997.generic_rock").value, dtype=float)
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError(
            f"boore_joyner1997.generic_rock table must have two columns (frequency, amplification), got {table.shape}"
        )
    return TabulatedAmplification(freq=jnp.asarray(table[:, 0]), amp=jnp.asarray(table[:, 1]))
