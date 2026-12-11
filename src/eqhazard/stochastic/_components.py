"""Abstract spectral components of the stochastic point-source model (source, path, site, duration, window).

Governing equations (contract phase-08 section 2.1; the equations live in the final implementations)
    ``AbstractSourceSpectrum``: displacement source spectrum ``E_s(f)`` of E7 [m s] and the duration corner of E12.
    ``AbstractPath``: geometric spreading and anelastic attenuation, ``Z(R) P_an(f, R)`` of E8 and E9.
    ``AbstractSite``: amplification and diminution, ``G(f)`` of E10.
    ``AbstractDuration``: ground-motion duration ``T_gm`` of E12 [s].
    ``AbstractWindow``: shaping window ``w(t)`` of E13.
Source reading
    Not applicable here: these classes carry signatures only. Each final implementation (``source_spectrum``,
    ``path``, ``site_amp``, ``duration_model``, ``windows``) quotes its source (Boore 2003) in its own docstring.
Design accuracy
    Not applicable.
AD modes and non-smooth points
    Declared by the final implementations; the abstract methods are pure functions of array fields.
Invariants
    Every component is an ``eqx.Module`` (a pytree) and final once implemented; none is a registry model (the
    generators that combine them are).
Provenance behaviour
    Not applicable.
Validity range
    Declared by the final implementations.
Known limitations
    Signatures use the named dimensions ``freq`` and ``time``; a component is evaluated for one distance at a time.
"""

import abc

import equinox as eqx
from jaxtyping import Array, Float

__all__ = ["AbstractDuration", "AbstractPath", "AbstractSite", "AbstractSourceSpectrum", "AbstractWindow"]


class AbstractSourceSpectrum(eqx.Module):
    """Displacement source spectrum and the corner frequency that sets the source duration."""

    @abc.abstractmethod
    def displacement(self, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Return ``E_s(f)`` of E7 [m s] at frequencies ``f`` [Hz]."""

    @abc.abstractmethod
    def duration_corner(self) -> Float[Array, ""]:
        """Return the corner frequency of E12 [Hz]: ``f_0`` (Brune) or ``f_a`` (two-corner)."""


class AbstractPath(eqx.Module):
    """Path effect: geometric spreading times anelastic attenuation."""

    @abc.abstractmethod
    def __call__(self, f: Float[Array, " freq"], r_km: Float[Array, ""]) -> Float[Array, " freq"]:
        """Return ``Z(R) P_an(f, R)`` (E8, E9) at frequencies ``f`` [Hz] and distance ``r_km`` [km]."""


class AbstractSite(eqx.Module):
    """Site effect: amplification and diminution."""

    @abc.abstractmethod
    def __call__(self, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
        """Return ``G(f)`` (E10) at frequencies ``f`` [Hz]."""


class AbstractDuration(eqx.Module):
    """Ground-motion duration model."""

    @abc.abstractmethod
    def __call__(self, fc: Float[Array, ""], r_km: Float[Array, ""]) -> Float[Array, ""]:
        """Return ``T_gm`` (E12) [s] for the source corner ``fc`` [Hz] and distance ``r_km`` [km]."""


class AbstractWindow(eqx.Module):
    """Shaping window applied to the white noise."""

    @abc.abstractmethod
    def __call__(self, t: Float[Array, " time"], t_gm: Float[Array, ""]) -> Float[Array, " time"]:
        """Return ``w(t)`` (E13) on the grid ``t`` [s] for the duration ``t_gm`` [s]."""
