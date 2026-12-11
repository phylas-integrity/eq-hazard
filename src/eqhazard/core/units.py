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
    conversion raises ``UnverifiedReference`` only if that entry is not VERIFIED. Velocity has one unit
    (``"m/s"``, nothing to convert); percent levels convert to fractions through ``convert_dimensionless``.
"""

import math

import jax.numpy as jnp
from jaxtyping import Array, Float

__all__ = [
    "ACCELERATION_UNITS",
    "ACC_UNITS",
    "ANGLE_UNITS",
    "AREA_UNITS",
    "LENGTH_UNITS",
    "MOMENT_UNITS",
    "TIME_UNITS",
    "convert_acceleration",
    "convert_angle",
    "convert_area",
    "convert_length",
    "convert_moment",
    "convert_time",
    "ln_acceleration_shift",
    "magnitude_from_moment",
    "moment_from_magnitude",
    "moment_magnitude_constants",
    "standard_gravity",
]

ACC_UNITS = "m/s^2"
ACCELERATION_UNITS = ("m/s^2", "cm/s^2", "g")
LENGTH_UNITS = ("km", "m", "mm")
TIME_UNITS = ("s", "ms")

_CM_PER_M = 100.0  # exact SI prefix, not a reference value
_M_PER_KM = 1000.0  # exact SI prefix, not a reference value
_MS_PER_S = 1000.0  # exact SI prefix, not a reference value
_MM_PER_M = 1000.0  # exact SI prefix, not a reference value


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
    if src == "km" and dst == "m":
        return x * _M_PER_KM
    if src == "m" and dst == "km":
        return x / _M_PER_KM
    # any pair involving mm goes through metres (two exact SI prefix steps at most)
    in_m = x if src == "m" else x * _M_PER_KM if src == "km" else x / _MM_PER_M
    return in_m if dst == "m" else in_m / _M_PER_KM if dst == "km" else in_m * _MM_PER_M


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


# ----------------------------------------------------------------------------------------------------------
# region phase02 (IR-1): velocity unit and dimensionless (percent) conversion
# ----------------------------------------------------------------------------------------------------------
__all__ += ["DIMENSIONLESS_UNITS", "VELOCITY_UNITS", "convert_dimensionless"]

VELOCITY_UNITS = ("m/s",)
DIMENSIONLESS_UNITS = ("1", "%")

_PERCENT_PER_ONE = 100.0  # exact: percent is one hundredth, not a reference value


def convert_dimensionless(x: Float[Array, "..."] | float, src: str, dst: str) -> Float[Array, "..."] | float:
    """Convert dimensionless quantities between a fraction (``"1"``) and a percentage (``"%"``).

    Parameters
    ----------
    x : float or Array
        Values in ``src`` units (for example a duration level of 95 ``"%"``).
    src, dst : str
        Source and destination unit names, members of ``DIMENSIONLESS_UNITS``.

    Returns
    -------
    float or Array
        Same type and shape as ``x``, in ``dst`` units. Percent to fraction is one IEEE division by 100, so a
        Python float result is correctly rounded.

    Raises
    ------
    ValueError
        For an unknown unit name.
    """
    for u in (src, dst):
        if u not in DIMENSIONLESS_UNITS:
            raise ValueError(f"unknown dimensionless unit {u!r}; expected one of {DIMENSIONLESS_UNITS}")
    if src == dst:
        return x
    return x / _PERCENT_PER_ONE if src == "%" else x * _PERCENT_PER_ONE


# endregion phase02 (IR-1)


# =========================================================================================================
# BEGIN phase 04 region (IF-04b): angle, area and moment conversions and the moment magnitude functions.
# Phase 02 adds its velocity and percent block above this region; Phase 08 W0 reuses, never redefines, these.
# =========================================================================================================
ANGLE_UNITS = ("deg", "rad")
AREA_UNITS = ("km^2", "m^2")
MOMENT_UNITS = ("N*m", "dyne*cm")

_M2_PER_KM2 = 1.0e6  # exact SI prefix squared, not a reference value
_DYNE_CM_PER_N_M = 1.0e7  # exact: 1 dyne = 1e-5 N and 1 cm = 1e-2 m, not a reference value
_DEG_PER_PI = 180.0  # structural: a half turn in degrees


def convert_angle(x: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert angles between ``"deg"`` and ``"rad"`` (one multiplication by pi/180 or 180/pi).

    Parameters
    ----------
    x : Array
        Angles in ``src`` units.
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
        if u not in ANGLE_UNITS:
            raise ValueError(f"unknown angle unit {u!r}; expected one of {ANGLE_UNITS}")
    if src == dst:
        return x
    return x * (math.pi / _DEG_PER_PI) if src == "deg" else x * (_DEG_PER_PI / math.pi)


def convert_area(x: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert areas between ``"km^2"`` and ``"m^2"`` (exact SI prefix squared).

    Parameters
    ----------
    x : Array
        Areas in ``src`` units.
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
        if u not in AREA_UNITS:
            raise ValueError(f"unknown area unit {u!r}; expected one of {AREA_UNITS}")
    if src == dst:
        return x
    return x * _M2_PER_KM2 if src == "km^2" else x / _M2_PER_KM2


def convert_moment(x: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert seismic moments between ``"N*m"`` and ``"dyne*cm"`` (CGS definition, exact).

    Parameters
    ----------
    x : Array
        Moments in ``src`` units.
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
        if u not in MOMENT_UNITS:
            raise ValueError(f"unknown moment unit {u!r}; expected one of {MOMENT_UNITS}")
    if src == dst:
        return x
    return x / _DYNE_CM_PER_N_M if src == "dyne*cm" else x * _DYNE_CM_PER_N_M


def moment_magnitude_constants() -> tuple[float, float]:
    """Return the Hanks and Kanamori (1979) slope ``k`` and offset ``c`` of ``M = k log10 M0 - c`` (E11).

    The printed form has ``M0`` in dyne cm. This is the single place the constants are read (DECISIONS-08 D4),
    through ``reference("hanks_kanamori1979.slope")`` and ``reference("hanks_kanamori1979.offset")``.

    Returns
    -------
    tuple of float
        ``(k, c)``.

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        While either registry key is not VERIFIED.
    """
    from eqhazard.testing.provenance import reference  # lazy: raises only when the constants are needed

    k = float(reference("hanks_kanamori1979.slope").value)  # pyright: ignore[reportArgumentType]  # why: scalar entry
    c = float(reference("hanks_kanamori1979.offset").value)  # pyright: ignore[reportArgumentType]  # why: scalar entry
    return k, c


def moment_from_magnitude(M: Float[Array, "*b"]) -> Float[Array, "*b"]:  # why: paper symbol
    """Return the seismic moment [N m] of moment magnitude ``M`` (E11): ``10^((M + c) / k)`` dyne cm, converted.

    Parameters
    ----------
    M : Array
        Moment magnitude.

    Returns
    -------
    Array
        Seismic moment [N m], same shape and dtype as ``M``; differentiable in forward and reverse mode.

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        While the Hanks and Kanamori keys are not VERIFIED.
    """
    k, c = moment_magnitude_constants()
    return convert_moment(10.0 ** ((M + c) / k), "dyne*cm", "N*m")


def magnitude_from_moment(M0: Float[Array, "*b"]) -> Float[Array, "*b"]:  # why: paper symbol
    """Return the moment magnitude of a seismic moment [N m] (E11): ``k log10(M0 in dyne cm) - c``.

    Parameters
    ----------
    M0 : Array
        Seismic moment [N m], positive.

    Returns
    -------
    Array
        Moment magnitude, same shape and dtype as ``M0``.

    Raises
    ------
    eqhazard.testing.provenance.UnverifiedReference
        While the Hanks and Kanamori keys are not VERIFIED.
    """
    k, c = moment_magnitude_constants()
    return k * jnp.log10(convert_moment(M0, "N*m", "dyne*cm")) - c


# END phase 04 region (IF-04b)


# =========================================================================================================
# BEGIN phase 08 region (IF-8): stress, density and velocity conversions (owner: Phase 08 W0a).
# Exact definitional factors (DECISIONS-08 D2), not registry values. Moment, moment magnitude, angle and area are
# Phase 04 IF-04b, above; this region never defines them. ``VELOCITY_UNITS`` (Phase 02, ``("m/s",)``) is left as is,
# because IM units are read from it as ``VELOCITY_UNITS[0]``; the wider set accepted by ``convert_velocity`` is
# ``VELOCITY_CONVERSION_UNITS``.
# =========================================================================================================
__all__ += [
    "DENSITY_UNITS",
    "STRESS_UNITS",
    "VELOCITY_CONVERSION_UNITS",
    "convert_density",
    "convert_stress",
    "convert_velocity",
]

STRESS_UNITS = ("Pa", "bar", "MPa")
DENSITY_UNITS = ("kg/m^3", "g/cm^3")
VELOCITY_CONVERSION_UNITS = ("m/s", "km/s", "cm/s")

_PA_PER_BAR = 1.0e5  # exact: the bar is defined as 100 000 Pa, not a reference value
_PA_PER_MPA = 1.0e6  # exact SI prefix mega, not a reference value
_KG_M3_PER_G_CM3 = 1.0e3  # exact: 1 g = 1e-3 kg and 1 cm^3 = 1e-6 m^3, not a reference value

# unit -> (numerator, denominator) of its size in the base unit (Pa, kg/m^3, m/s); one correctly rounded operation
# results when either the numerator or the denominator of the combined ratio is 1.
_STRESS_SIZE = {"Pa": (1.0, 1.0), "bar": (_PA_PER_BAR, 1.0), "MPa": (_PA_PER_MPA, 1.0)}
_DENSITY_SIZE = {"kg/m^3": (1.0, 1.0), "g/cm^3": (_KG_M3_PER_G_CM3, 1.0)}
_VELOCITY_SIZE = {"m/s": (1.0, 1.0), "km/s": (_M_PER_KM, 1.0), "cm/s": (1.0, _CM_PER_M)}


def _convert_sized(
    x: Float[Array, "..."], src: str, dst: str, sizes: dict[str, tuple[float, float]], kind: str
) -> Float[Array, "..."]:
    """Convert ``x`` from ``src`` to ``dst`` with the size table ``sizes``; ``kind`` names the quantity in errors."""
    for u in (src, dst):
        if u not in sizes:
            raise ValueError(f"unknown {kind} unit {u!r}; expected one of {tuple(sizes)}")
    if src == dst:
        return x
    num_src, den_src = sizes[src]
    num_dst, den_dst = sizes[dst]
    return x * (num_src * den_dst) / (den_src * num_dst)


def convert_stress(x: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert stress (stress drop) between ``"Pa"``, ``"bar"`` (1 bar = 10^5 Pa, exact) and ``"MPa"``.

    Parameters
    ----------
    x : Array
        Stress in ``src`` units.
    src, dst : str
        Source and destination unit names, members of ``STRESS_UNITS``.

    Returns
    -------
    Array
        Same shape and dtype as ``x``, in ``dst`` units; linear, differentiable in forward and reverse mode.

    Raises
    ------
    ValueError
        For an unknown unit name.
    """
    return _convert_sized(x, src, dst, _STRESS_SIZE, "stress")


def convert_density(x: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert density between ``"kg/m^3"`` and ``"g/cm^3"`` (1 g/cm^3 = 10^3 kg/m^3, exact).

    Parameters
    ----------
    x : Array
        Density in ``src`` units.
    src, dst : str
        Source and destination unit names, members of ``DENSITY_UNITS``.

    Returns
    -------
    Array
        Same shape and dtype as ``x``, in ``dst`` units.

    Raises
    ------
    ValueError
        For an unknown unit name.
    """
    return _convert_sized(x, src, dst, _DENSITY_SIZE, "density")


def convert_velocity(x: Float[Array, "..."], src: str, dst: str) -> Float[Array, "..."]:
    """Convert velocity between ``"m/s"``, ``"km/s"`` and ``"cm/s"`` (SI prefixes, exact).

    Parameters
    ----------
    x : Array
        Velocity in ``src`` units.
    src, dst : str
        Source and destination unit names, members of ``VELOCITY_CONVERSION_UNITS``.

    Returns
    -------
    Array
        Same shape and dtype as ``x``, in ``dst`` units. ``cm/s`` to ``m/s`` is one IEEE division by 100.

    Raises
    ------
    ValueError
        For an unknown unit name.
    """
    return _convert_sized(x, src, dst, _VELOCITY_SIZE, "velocity")


# END phase 08 region (IF-8)


# =========================================================================================================
# BEGIN phase 03 region (contract phase-03 section 2.2): the ln shift between acceleration units (S1).
# Phases 02 and 04 add their own regions above; nothing in this region is read by them.
# =========================================================================================================
def ln_acceleration_shift(src: str, dst: str) -> float:
    """Return ``ln(convert_acceleration(1, src, dst))``, the additive shift of ln SA between two units.

    A ground-motion model predicts ``ln Y`` with ``Y`` in g; ``ln Y[m/s^2] = ln Y[g] + ln_acceleration_shift("g",
    "m/s^2")`` (S1). Only this module adds ``ln g_n`` (lesson 5). The factor is formed in Python floats so the
    shift does not depend on the JAX default dtype.

    Parameters
    ----------
    src, dst : str
        Source and destination acceleration units (``ACCELERATION_UNITS``).

    Returns
    -------
    float
        ``ln(a[dst] / a[src])`` for one physical acceleration ``a``; 0.0 when ``src == dst``.

    Raises
    ------
    ValueError
        For an unknown unit name.
    eqhazard.testing.provenance.UnverifiedReference
        If ``"g"`` is involved and ``standard_gravity`` is UNVERIFIED.
    """
    return math.log(_ms2_per_unit(src) / _ms2_per_unit(dst))


# END phase 03 region (contract phase-03 section 2.2)
