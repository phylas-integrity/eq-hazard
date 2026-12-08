"""Unit conventions and the only unit conversions in eq-hazard.

Internal convention (fixed; every library array uses it unless a field says otherwise)
    acceleration m/s^2; velocity m/s; displacement m; time s; frequency Hz; distance km (rupture and site
    geometry, as in the ground-motion-model literature); magnitude dimensionless; Vs30 m/s; depth km;
    rate 1/yr; duration yr; probability dimensionless. ``Motion.units`` is ``"m/s^2"`` inside the
    library; readers convert on ingest with ``convert_acceleration``.
Governing equations
    ``a[m/s^2] = a[g] * g_n`` (g_n, the standard gravity, is read through
    ``eqhazard.testing.provenance.reference("standard_gravity")``); ``a[m/s^2] = a[cm/s^2] / 100``
    (exact SI prefix); ``x[m] = 1000 x[km]`` (exact SI prefix); ``t[s] = t[ms] / 1000`` (exact SI prefix).
Design accuracy
    One multiplication or division (round-off only). ``t[s] = t[ms] / 1000`` is one IEEE division, which is
    correctly rounded: for a float ``x`` it equals ``float(Fraction(x) / 1000)`` exactly (contract E17).
AD modes and non-smooth points
    All conversions are linear in the data and differentiable in forward and reverse mode.
Invariants
    Round trips (for example ``g -> m/s^2 -> g``) are the identity to round-off.
Provenance behaviour
    Unit conversion does not change provenance.
Validity range
    Units ``"g"``, ``"cm/s^2"``, ``"m/s^2"`` for acceleration; ``"km"``, ``"m"`` for length; ``"s"``, ``"ms"``
    for time.
Known limitations
    The standard gravity is read lazily from registry key ``standard_gravity`` (VERIFIED, a defined constant
    tabulated in the BIPM SI Brochure), so importing this module never reads the registry. A ``g``
    conversion raises ``UnverifiedReference`` only if that entry is not VERIFIED. No velocity unit is defined
    yet (Phase 02 adds one with peak ground velocity).
"""

from jaxtyping import Array, Float

__all__ = [
    "ACCELERATION_UNITS",
    "ACC_UNITS",
    "LENGTH_UNITS",
    "TIME_UNITS",
    "convert_acceleration",
    "convert_length",
    "convert_time",
    "standard_gravity",
]

ACC_UNITS = "m/s^2"
ACCELERATION_UNITS = ("m/s^2", "cm/s^2", "g")
LENGTH_UNITS = ("km", "m")
TIME_UNITS = ("s", "ms")

_CM_PER_M = 100.0  # exact SI prefix, not a reference value
_M_PER_KM = 1000.0  # exact SI prefix, not a reference value
_MS_PER_S = 1000.0  # exact SI prefix, not a reference value


def standard_gravity() -> float:
    """Return the standard gravity g_n in m/s^2 from the reference registry.

    Returns
    -------
    float
        g_n [m/s^2].

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        While registry key ``standard_gravity`` is not VERIFIED.
    """
    from eqhazard.testing.provenance import reference  # lazy: raises only when g is actually needed

    return float(reference("standard_gravity").value)  # pyright: ignore[reportArgumentType]  # why: scalar entry


def _ms2_per_unit(unit: str) -> float:
    if unit == "m/s^2":
        return 1.0
    if unit == "cm/s^2":
        return 1.0 / _CM_PER_M
    if unit == "g":
        return standard_gravity()
    raise ValueError(f"unknown acceleration unit {unit!r}; expected one of {ACCELERATION_UNITS}")


def convert_acceleration(a: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert accelerations between ``"m/s^2"``, ``"cm/s^2"`` and ``"g"``.

    Parameters
    ----------
    a : Array
        Acceleration values in ``src`` units.
    src, dst : str
        Source and destination unit names.

    Returns
    -------
    Array
        Same shape and dtype as ``a``, in ``dst`` units.

    Raises
    ------
    ValueError
        For an unknown unit name.
    eqhazard.testing.provenance.UnverifiedReference
        If ``"g"`` is involved and ``standard_gravity`` is UNVERIFIED.
    """
    if src == dst:
        _ms2_per_unit(src)  # validates the name; "g" raises while unverified, by design
        return a
    return a * (_ms2_per_unit(src) / _ms2_per_unit(dst))


def convert_length(x: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert lengths between ``"km"`` and ``"m"``.

    Parameters
    ----------
    x : Array
        Lengths in ``src`` units.
    src, dst : str
        Source and destination unit names.

    Returns
    -------
    Array
        Same shape and dtype as ``x``, in ``dst`` units.

    Raises
    ------
    ValueError
        For an unknown unit name.
    """
    for u in (src, dst):
        if u not in LENGTH_UNITS:
            raise ValueError(f"unknown length unit {u!r}; expected one of {LENGTH_UNITS}")
    if src == dst:
        return x
    return x * _M_PER_KM if src == "km" else x / _M_PER_KM


def convert_time(x: Float[Array, "..."] | float, src: str, dst: str) -> Float[Array, "..."] | float:
    """Convert times between ``"s"`` and ``"ms"``.

    Parameters
    ----------
    x : float or Array
        Times in ``src`` units.
    src, dst : str
        Source and destination unit names.

    Returns
    -------
    float or Array
        Same type and shape as ``x``, in ``dst`` units. Milliseconds to seconds is one IEEE division by 1000,
        so a Python float result is correctly rounded.

    Raises
    ------
    ValueError
        For an unknown unit name.
    """
    for u in (src, dst):
        if u not in TIME_UNITS:
            raise ValueError(f"unknown time unit {u!r}; expected one of {TIME_UNITS}")
    if src == dst:
        return x
    return x / _MS_PER_S if src == "ms" else x * _MS_PER_S
