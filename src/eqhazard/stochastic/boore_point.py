# why: third-party typing gap (jax.numpy stubs), see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Boore (2003) stochastic point-source simulator: target spectrum, windowed-noise synthesis, batched generator.

Governing equations (contract phase-08 E11 and E13 to E19; Fourier conventions E1 to E3 are those of ``spectral``)
    E11 target FAS: ``A(f) = (2 pi f)^2 E_s(f) Z(R) P_an(f, R) G(f)`` [m/s], ``A(0) = 0`` (the ``f^2`` factor), on the
    one-sided grid.
    E12 duration: ``T_gm = duration(f_c, R)`` with ``f_c`` the source's duration corner.
    E13 window: ``w(t) = window(t, T_gm)`` on ``t_n = n dt``.
    E14 to E16 synthesis: noise ``xi`` from a record key, ``N~ = rfft(w xi) / sqrt(S)``, ``X = A N~``,
    ``a = irfft(X, n=N) / dt`` (``spectral.synthesize_from_target``).
    E18 keys: ``k_{r,c} = fold_in(fold_in(K, r), c)`` for record ``r`` and component ``c`` (``_config.record_key``).
    E19 config hash: ``sha256`` of the canonical JSON of the generator configuration (``config``).
Source reading (mandatory step 0, lesson 6; Boore, D. M. 2003, Pure Appl. Geophys. 160, pp. 635 to 676, read from
the PDF text layer ``contracts/verify08/pdf/boore2003.txt``)
    Eq. (1), p. 637: "Y(M0, R, f) = E(M0, f) P(R, f) G(f) I(f)", the spectrum of the motion at a site as the product
    of source (E), path (P), site (G) and instrument or type-of-motion (I) terms. Here ``I(f)`` is the factor
    ``(2 pi f)^2`` that turns a displacement spectrum into acceleration (``source_spectrum.acceleration_source``).
    Section "Simulations of Time Series", p. 652: "White noise (Gaussian or uniform) is generated for a duration given
    by the duration of the motion (Fig. 14a); this noise is then windowed (Fig. 14b); the windowed noise is
    transformed into the frequency domain (Fig. 14c); the spectrum is normalized by the square-root of the mean square
    amplitude spectrum (Fig. 14d); the normalized spectrum is multiplied by the ground motion spectrum Y (Fig. 14e);
    the resulting spectrum is transformed back to the time domain (Fig. 14f)."
    Agreement with the contract: ``synthesize`` follows those six steps in that order (the order of windowing and
    filtering matters: the noise is windowed first). The Fourier normalization, the key derivation (E18) and the
    config hash (E19) are design rules of the contract, not of the paper.
    Table 4 (AS00) parameter set, read by ``as00_params``: the contract names the quantities (``rho_s``, ``beta_s``,
    ``V``, ``<R_tp>``, ``F``, ``R0``, spreading hinge and exponent, ``Q0`` and ``eta``, ``c_Q``, the source-duration
    factor, the path-duration slope, ``f_max``, ``kappa0``); no number is typed here, the caller passes the mapping
    read from the registry leaf ``boore2003_smsim.table4_as00`` (key names and units: ``TABLE4_KEYS``).
Design accuracy
    Round-off only (FFT products): ``dt DFT(a)_k = A_k N~_k`` and E3 hold to ``gamma_n``, ``n = O(N)``.
AD modes and non-smooth points
    ``synthesize`` and ``synthesize_spectrum``: ``jvp`` and ``vjp`` in every array leaf of ``BooreParams`` (the key is
    not differentiable). Non-smooth points are those of the components (hinges in ``r_km``, ``Q`` transition
    frequencies, onset ``t' = 0``) and the boxcar window. ``simulate`` is not differentiable (concrete parameters).
Invariants
    ``seed_reproducibility`` (registry smoke case); ``E|N~_k|^2 = 1`` hence ``E[FAS^2] = A^2`` (E17).
Provenance behaviour
    ``simulate`` and ``regenerate`` are generators: ``Provenance.SYNTHETIC_STOCHASTIC`` with ``config_hash`` set.
Validity range
    ``dt > 0``, ``capacity`` even and at least 2, ``r_km > 0``, ``n >= 1``, ``chunk_size >= 1``.
Known limitations
    One distance per parameter set. The base key is not part of the config hash (it is an argument of ``regenerate``).
    Bitwise equality of a record holds for the same config (same chunk size and program), not across chunk sizes.
"""

import dataclasses
import hashlib
from collections.abc import Mapping
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float, Key

from eqhazard.core import units
from eqhazard.core.interfaces import AbstractStochasticModel, ModelEntry, ModelMetadata, Motion, PRNGKey
from eqhazard.motion.provenance import Provenance
from eqhazard.stochastic._components import (
    AbstractDuration,
    AbstractPath,
    AbstractSite,
    AbstractSourceSpectrum,
    AbstractWindow,
)
from eqhazard.stochastic._config import (
    ALGORITHM_VERSION,
    ConfigStore,
    config_hash,
    params_to_config,
    record_key,
)
from eqhazard.stochastic.duration_model import BooreDuration
from eqhazard.stochastic.path import BoorePath, PiecewiseSpreading, ThreeSegmentQ, power_law_q
from eqhazard.stochastic.site_amp import DiminutionSite, TabulatedAmplification, unit_amplification
from eqhazard.stochastic.source_spectrum import BruneSource, TwoCornerSource, as00_corners
from eqhazard.stochastic.spectral import (
    Normalization,
    normalized_noise_spectrum,
    rfft_grid,
    synthesize_from_target,
)
from eqhazard.stochastic.windows import BoxcarWindow, SaragoniHart

__all__ = [
    "ENTRIES",
    "TABLE4_KEYS",
    "BooreParams",
    "BoorePointSimulator",
    "as00_params",
    "synthesize",
    "synthesize_spectrum",
    "target_fas",
]

MODEL_KEY = "stochastic.boore_point"


class BooreParams(eqx.Module):
    """Final. The differentiable parameter PyTree of the point-source simulator (E11 to E13).

    Attributes
    ----------
    source : AbstractSourceSpectrum
        Source spectrum ``E_s`` (E7) and duration corner.
    path : AbstractPath
        Spreading and anelastic attenuation (E8, E9).
    site : AbstractSite
        Site amplification and diminution (E10).
    duration : AbstractDuration
        Ground-motion duration model (E12).
    window : AbstractWindow
        Shaping window (E13).
    r_km : scalar Array
        Distance [km], ``> 0``.
    """

    source: AbstractSourceSpectrum
    path: AbstractPath
    site: AbstractSite
    duration: AbstractDuration
    window: AbstractWindow
    r_km: Float[Array, ""]


def target_fas(params: BooreParams, f: Float[Array, " freq"]) -> Float[Array, " freq"]:
    """Return the target Fourier amplitude spectrum ``A(f) = (2 pi f)^2 E_s Z P_an G`` [m/s] (E11).

    Parameters
    ----------
    params : BooreParams
        Component parameters and distance.
    f : Array of shape ``(freq,)``
        Frequencies [Hz]; ``A(0) = 0`` because of the ``f^2`` factor.

    Returns
    -------
    Array of shape ``(freq,)``
        Target FAS [m/s].
    """
    acc_source = (2.0 * jnp.pi * f) ** 2 * params.source.displacement(f)
    return acc_source * params.path(f, params.r_km) * params.site(f)


def _check_grid(capacity: int, dt: float) -> None:
    if capacity < 2 or capacity % 2 != 0:
        raise ValueError(f"capacity must be even and at least 2 (E1), got {capacity}")
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}")


def _window_and_target(
    params: BooreParams, capacity: int, dt: float
) -> tuple[Float[Array, " time"], Float[Array, " freq"]]:
    """Return the window ``w(t_n)`` (E12, E13) and the target ``A(f_k)`` (E11) for this parameter set."""
    dtype = jnp.result_type(params.r_km)
    dt_a = jnp.asarray(dt, dtype)
    f = rfft_grid(capacity, dt_a)
    t = jnp.arange(capacity, dtype=dtype) * dt_a
    t_gm = params.duration(params.source.duration_corner(), params.r_km)
    return params.window(t, t_gm), target_fas(params, f)


def synthesize_spectrum(
    params: BooreParams,
    keys: Key[Array, " record"],
    *,
    capacity: int,
    dt: float,
    normalization: Normalization,
) -> Complex[Array, "record freq"]:
    """Return the synthesized one-sided spectra ``X_k = A(f_k) N~_k`` of E16, one row per key.

    Parameters
    ----------
    params : BooreParams
        Component parameters and distance.
    keys : Array of typed keys, shape ``(record,)``
        One typed key per record (derive with ``_config.record_key``, E18).
    capacity : int
        Number of time samples ``N`` (static, even).
    dt : float
        Sample interval [s], ``> 0``.
    normalization : {"realization", "expected"}
        Noise normalization (E15).

    Returns
    -------
    Array of shape ``(record, N / 2 + 1)``
        Complex spectra [m/s]; ``irfft(X) / dt`` is the time series of ``synthesize``.

    Raises
    ------
    ValueError
        If ``capacity`` is odd or smaller than 2, or ``dt`` is not positive.
    """
    _check_grid(capacity, dt)
    w, a = _window_and_target(params, capacity, dt)
    noise = jax.vmap(normalized_noise_spectrum, in_axes=(0, None, None))(keys, w, normalization)
    return a.astype(noise.real.dtype) * noise


def synthesize(
    params: BooreParams,
    keys: Key[Array, " record"],
    *,
    capacity: int,
    dt: float,
    normalization: Normalization,
) -> Float[Array, "record time"]:
    """Return the acceleration time series ``a_n = irfft(A N~, n=N) / dt`` [m/s^2], one row per key (E13 to E16).

    Pure and differentiable in the array leaves of ``params``; ``n_valid = N`` (no truncation).

    Parameters
    ----------
    params, keys, capacity, dt, normalization
        See ``synthesize_spectrum``.

    Returns
    -------
    Array of shape ``(record, N)``
        Acceleration [m/s^2].

    Raises
    ------
    ValueError
        If ``capacity`` is odd or smaller than 2, or ``dt`` is not positive.
    """
    _check_grid(capacity, dt)
    w, a = _window_and_target(params, capacity, dt)
    noise = jax.vmap(normalized_noise_spectrum, in_axes=(0, None, None))(keys, w, normalization)
    return synthesize_from_target(a, noise, capacity, jnp.asarray(dt, w.dtype))


TABLE4_KEYS: dict[str, str] = {
    "rho_s": "g/cm^3",
    "beta_s": "km/s",
    "V": "-",
    "R_tp": "-",
    "F": "-",
    "R0": "km",
    "R1": "km",
    "p1": "-",
    "Q0": "-",
    "eta": "-",
    "c_Q": "km/s",
    "c_s": "-",
    "slope": "s/km",
    "f_max": "Hz",
    "kappa0": "s",
}  # key -> units of the entries ``as00_params`` expects in ``table4`` (the paper's Table 4 units)


def as00_params(
    m0: Float[Array, ""],
    m: Float[Array, ""],
    r_km: Float[Array, ""],
    *,
    table4: Mapping[str, float],
    table3: Float[Array, "row col"],
    site: TabulatedAmplification,
    window: AbstractWindow,
) -> BooreParams:
    """Return the Table 4 (AS00) parameter set of Boore (2003) as ``BooreParams`` (E7 to E13).

    ``TwoCornerSource`` with the Table 3 corners of magnitude ``m``, eq (9) spreading with one hinge, power-law ``Q``,
    ``T_gm = c_s / f_a + slope R`` (one duration node at ``R = 0``), ``f_max`` and ``kappa0``. Nothing numeric is typed
    here: the caller passes ``table4 = reference("boore2003_smsim.table4_as00")`` as a mapping with the keys of
    ``TABLE4_KEYS`` (in the units listed there), ``table3 = reference("boore2003_smsim.table3_as00").value``,
    ``site = generic_rock_from_reference()`` and ``m0 = units.moment_from_magnitude(m)``. The key names are this
    module's request to the provenance auditor.

    Parameters
    ----------
    m0 : scalar Array
        Seismic moment [N m].
    m : scalar Array
        Moment magnitude (selects the Table 3 corners).
    r_km : scalar Array
        Distance [km].
    table4 : mapping of str to float
        Table 4 values keyed by ``TABLE4_KEYS``.
    table3 : Array of shape ``(7, 3)``
        Table 3 coefficients (layout of ``as00_corners``).
    site : TabulatedAmplification
        Amplification table.
    window : AbstractWindow
        Shaping window (its constants come from the registry leaves ``window_*``).

    Returns
    -------
    BooreParams
        Parameters in internal units.

    Raises
    ------
    KeyError
        If ``table4`` lacks a key of ``TABLE4_KEYS``.
    """
    missing = [k for k in TABLE4_KEYS if k not in table4]
    if missing:
        raise KeyError(f"table4 lacks keys {missing} (expected {sorted(TABLE4_KEYS)})")
    dtype = jnp.result_type(m0)
    t = {k: jnp.asarray(table4[k], dtype) for k in TABLE4_KEYS}
    fa, fb, eps = as00_corners(m, table3)
    source = TwoCornerSource(
        m0=m0,
        f_a=fa,
        f_b=fb,
        eps_s=eps,
        beta=units.convert_velocity(t["beta_s"], "km/s", "m/s"),
        rho=units.convert_density(t["rho_s"], "g/cm^3", "kg/m^3"),
        radiation=t["R_tp"],
        partition=t["V"],
        free_surface=t["F"],
        r_ref=t["R0"],
    )
    path = BoorePath(
        PiecewiseSpreading(t["R1"][None], t["p1"][None], t["R0"]),
        power_law_q(t["Q0"], t["eta"], units.convert_velocity(t["c_Q"], "km/s", "m/s")),
    )
    zero = jnp.zeros((1,), dtype)
    return BooreParams(
        source=source,
        path=path,
        site=DiminutionSite(site, t["kappa0"], t["f_max"]),
        duration=BooreDuration(t["c_s"], zero, zero, t["slope"]),
        window=window,
        r_km=jnp.asarray(r_km, dtype),
    )


# ---------------------------------------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------------------------------------
_CLASSES: dict[str, type] = {
    c.__name__: c
    for c in (
        BooreParams,
        BruneSource,
        TwoCornerSource,
        BoorePath,
        PiecewiseSpreading,
        ThreeSegmentQ,
        DiminutionSite,
        TabulatedAmplification,
        BooreDuration,
        SaragoniHart,
        BoxcarWindow,
    )
}  # the final component classes a stored config can name (``regenerate`` rebuilds the parameters from it)


def _describe(obj: eqx.Module, prefix: str, types: dict[str, str], shapes: dict[str, list[int]]) -> None:
    """Record the class name of every module node and the shape of every array leaf, keyed by ``keystr`` path."""
    types[prefix] = type(obj).__name__
    for fld in dataclasses.fields(obj):
        value = getattr(obj, fld.name)
        name = f"{prefix}.{fld.name}"
        if isinstance(value, eqx.Module):
            _describe(value, name, types, shapes)
        else:
            shapes[name] = [int(d) for d in np.shape(value)]


def _build(prefix: str, static: dict[str, Any], leaves: dict[str, Any], dtype: Any) -> Any:
    """Rebuild the module at ``prefix`` from the stored ``float.hex`` leaves (exact inverse of ``params_to_config``)."""
    cls = _CLASSES[static["types"][prefix]]
    kwargs: dict[str, Any] = {}
    for fld in dataclasses.fields(cls):
        name = f"{prefix}.{fld.name}"
        if name in static["types"]:
            kwargs[fld.name] = _build(name, static, leaves, dtype)
        else:
            flat = np.array([float.fromhex(h) for h in leaves[name]], dtype=np.float64)
            kwargs[fld.name] = jnp.asarray(flat.reshape(static["shapes"][name]), dtype)
    return cls(**kwargs)


def _table_hashes(params: BooreParams) -> dict[str, str]:
    """Return ``{table name: sha256 of the table bytes}`` for the tabulated inputs (E19)."""
    if not isinstance(params.site, DiminutionSite):
        return {}
    amp = params.site.amplification
    data = np.concatenate([np.asarray(amp.freq, np.float64), np.asarray(amp.amp, np.float64)]).tobytes()
    return {"site_amplification": hashlib.sha256(data).hexdigest()}


@eqx.filter_jit
def _chunk(
    params: BooreParams,
    base_key: PRNGKey,
    start: Array,
    capacity: int,
    dt: float,
    normalization: Normalization,
    chunk_size: int,
    n_comp: int,
) -> Float[Array, "record component time"]:
    """Generate records ``start .. start + chunk_size - 1`` of every component with static shapes (E18)."""
    idx = start + jnp.arange(chunk_size)
    comps = []
    for c in range(n_comp):
        keys = jax.vmap(lambda r, c=c: record_key(base_key, r, c))(idx)
        comps.append(synthesize(params, keys, capacity=capacity, dt=dt, normalization=normalization))
    return jnp.stack(comps, axis=1)


class BoorePointSimulator(AbstractStochasticModel):
    """Final. Batched stochastic point-source generator (Boore 2003; E11 to E19).

    Parameters
    ----------
    dt : float
        Sample interval [s], ``> 0`` (static).
    components : tuple of str
        Component names; each gets an independent noise record (E18), at least one (static).
    normalization : {"realization", "expected"}
        Noise normalization (E15; static).
    chunk_size : int
        Records per jitted chunk program, ``>= 1`` (static); the last chunk is generated at full size and sliced.

    Notes
    -----
    ``simulate`` needs concrete parameters (it computes the config hash). Differentiate through the module-level
    ``synthesize`` instead.
    """

    metadata: ClassVar[ModelMetadata] = ModelMetadata(
        key=MODEL_KEY,
        name="Boore (2003) stochastic point-source simulator",
        references=("10.1007/PL00012553",),
        ad_modes=frozenset({"jvp", "vjp"}),
        non_smooth=(
            "r_km at a spreading hinge",
            "f at the Q transition frequencies f_t1 and f_t2",
            "window onset t' = 0",
            "boxcar window edges",
        ),
        invariants=frozenset({"seed_reproducibility"}),
        family="stochastic",
    )
    dt: float = eqx.field(static=True)
    components: tuple[str, ...] = eqx.field(static=True)
    normalization: Normalization = eqx.field(static=True)
    chunk_size: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (``ValueError``)."""
        if not self.dt > 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if len(self.components) < 1:
            raise ValueError("components must name at least one component")
        if self.normalization not in ("realization", "expected"):
            raise ValueError(f"normalization must be 'realization' or 'expected', got {self.normalization!r}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {self.chunk_size}")

    def config(self, params: BooreParams, *, capacity: int) -> dict[str, Any]:
        """Return the E19 configuration of this generator, the parameters and the capacity.

        Parameters
        ----------
        params : BooreParams
            Concrete parameters.
        capacity : int
            Samples per record (static, even).

        Returns
        -------
        dict
            ``config_hash(config)`` is the hash stored in every generated ``Motion``.

        Raises
        ------
        ValueError
            If a parameter is a JAX tracer.
        """
        types: dict[str, str] = {}
        shapes: dict[str, list[int]] = {}
        _describe(params, "", types, shapes)
        return {
            "model": MODEL_KEY,
            "algorithm_version": ALGORITHM_VERSION,
            "dtype": np.dtype(jnp.result_type(params.r_km)).name,
            "dt": float(self.dt),
            "capacity": int(capacity),
            "chunk_size": int(self.chunk_size),
            "components": list(self.components),
            "normalization": self.normalization,
            "params": params_to_config(params),
            "static": {"types": types, "shapes": shapes},
            "tables": _table_hashes(params),
        }

    def _motion(self, acc: Array, r_km: float, digest: str) -> Motion:
        return Motion.create(
            acc,
            self.dt,
            provenance=Provenance.SYNTHETIC_STOCHASTIC,
            source=f"stochastic:{MODEL_KEY}",
            components=self.components,
            distances=(("rhyp", r_km),),
            config_hash=digest,
        )

    def _program(self, params: BooreParams, key: PRNGKey, capacity: int, start: int) -> Array:
        return _chunk(
            params,
            key,
            jnp.asarray(start, jnp.int32),
            capacity,
            self.dt,
            self.normalization,
            self.chunk_size,
            len(self.components),
        )

    def simulate(self, params: BooreParams, key: PRNGKey, *, n: int, capacity: int) -> Motion:
        """Simulate records ``0 .. n - 1`` in chunks of ``chunk_size`` (E13 to E19).

        Parameters
        ----------
        params : BooreParams
            Concrete parameters (not traced).
        key : PRNGKey
            Typed base key ``K``; record ``r``, component ``c`` uses ``fold_in(fold_in(K, r), c)`` (E18).
        n : int
            Number of records, ``>= 1``.
        capacity : int
            Samples per record (even).

        Returns
        -------
        Motion
            ``acc`` of shape ``(n, component, capacity)``, ``SYNTHETIC_STOCHASTIC``, with ``config_hash``.

        Raises
        ------
        ValueError
            For a tracer in ``params``, ``n < 1``, an invalid ``capacity`` or ``r_km <= 0``.
        """
        cfg = self.config(params, capacity=capacity)  # first: refuses tracers
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        _check_grid(capacity, self.dt)
        r_km = float(params.r_km)
        if not r_km > 0:
            raise ValueError(f"r_km must be positive, got {r_km}")
        parts = [self._program(params, key, capacity, start)[: n - start] for start in range(0, n, self.chunk_size)]
        return self._motion(jnp.concatenate(parts, axis=0), r_km, config_hash(cfg))

    def regenerate(self, store: ConfigStore, config_hash: str, key: PRNGKey, record: int) -> Motion:
        """Rebuild one record from a stored config and the base key, bitwise equal to ``simulate`` (E18, E19).

        The chunk containing ``record`` is regenerated with the same program and the record is returned alone.

        Parameters
        ----------
        store : ConfigStore
            Store holding the config registered under ``config_hash``.
        config_hash : str
            Hash of the generating config.
        key : PRNGKey
            The base key used by ``simulate``.
        record : int
            Global record index, ``>= 0``.

        Returns
        -------
        Motion
            ``acc`` of shape ``(component, capacity)``.

        Raises
        ------
        KeyError
            If the hash is unknown to ``store``.
        ValueError
            If ``record < 0`` or the stored config does not match this generator's static fields.
        """
        if record < 0:
            raise ValueError(f"record must be non-negative, got {record}")
        cfg = store.lookup(config_hash)
        mismatches = []
        if cfg["model"] != MODEL_KEY:
            mismatches.append("model")
        if float.fromhex(cfg["dt"]) != float(self.dt):
            mismatches.append("dt")
        if cfg["chunk_size"] != self.chunk_size:
            mismatches.append("chunk_size")
        if tuple(cfg["components"]) != self.components:
            mismatches.append("components")
        if cfg["normalization"] != self.normalization:
            mismatches.append("normalization")
        if mismatches:
            raise ValueError(f"stored config differs from this generator in: {', '.join(mismatches)} (chunk_size etc.)")
        params = _build("", cfg["static"], cfg["params"], np.dtype(cfg["dtype"]))
        first = (record // self.chunk_size) * self.chunk_size
        acc = self._program(params, key, int(cfg["capacity"]), first)[record - first]
        return self._motion(acc, float(params.r_km), config_hash)


# ---------------------------------------------------------------------------------------------------------
# Registry entry (no reference() call: design parameters only, so the generated invariant tests never block)
# ---------------------------------------------------------------------------------------------------------
_SMOKE_STORE = ConfigStore()
_SMOKE_CAPACITY = 128
_SMOKE_RECORDS = 4


def _design_params() -> BooreParams:
    """Return a synthetic parameter set (design values, not a published set) that exercises every component."""
    c = jnp.asarray
    source = BruneSource(*(c(v) for v in (3.0e18, 2.0e7, 3300.0, 2700.0, 0.55, 0.7, 1.9, 1.5, 5.3e6)))
    path = BoorePath(PiecewiseSpreading(c([40.0]), c([0.5]), c(1.5)), power_law_q(c(180.0), c(0.5), c(3500.0)))
    return BooreParams(
        source=source,
        path=path,
        site=DiminutionSite(unit_amplification(jnp.result_type(float)), c(0.03), c(jnp.inf)),
        duration=BooreDuration(c(0.5), c([0.0]), c([0.0]), c(0.05)),
        window=SaragoniHart(c(0.2), c(0.05), c(0.5), c(0.01)),
        r_km=c(25.0),
    )


def _simulator() -> BoorePointSimulator:
    return BoorePointSimulator(dt=0.02, components=("H1", "H2"), normalization="realization", chunk_size=_SMOKE_RECORDS)


def _smoke() -> dict[str, Any]:
    from eqhazard.testing.invariants import SeedCase  # lazy: the library never imports the testing package eagerly

    sim = _simulator()
    params = _design_params()
    digest = _SMOKE_STORE.register(sim.config(params, capacity=_SMOKE_CAPACITY))

    def generate(h: str, key: PRNGKey) -> Motion:
        cfg = _SMOKE_STORE.lookup(h)
        rebuilt = _build("", cfg["static"], cfg["params"], np.dtype(cfg["dtype"]))
        return sim.simulate(rebuilt, key, n=_SMOKE_RECORDS, capacity=int(cfg["capacity"]))

    seed = int(digest[:8], 16)  # the seed is derived from the config hash, never a literal (P08-C06 scan)
    return {"seed_reproducibility": SeedCase(generate=generate, config_hash=digest, key=jax.random.key(seed))}


ENTRIES: tuple[ModelEntry, ...] = (ModelEntry(BoorePointSimulator.metadata, factory=_simulator, smoke_case=_smoke),)
