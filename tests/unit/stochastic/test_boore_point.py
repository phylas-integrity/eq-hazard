"""Unit tests of ``eqhazard.stochastic.boore_point`` (contract phase-08 E11, E13 to E19; owner W8, wave 2).

Reference key: none read. Every component here is a test double with a closed-form output (so the expected spectrum
is rebuilt independently with NumPy from eq (1) of Boore (2003): ``Y = E P G I`` with ``I = (2 pi f)^2``), or a real
component built from test design parameters (deliberately not Boore's published values).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float, TypeCheckError

from eqhazard.core.interfaces import Motion
from eqhazard.motion.provenance import Provenance
from eqhazard.stochastic._components import (
    AbstractDuration,
    AbstractPath,
    AbstractSite,
    AbstractSourceSpectrum,
    AbstractWindow,
)
from eqhazard.stochastic._config import ConfigStore, config_hash, record_key
from eqhazard.stochastic.boore_point import (
    BooreParams,
    BoorePointSimulator,
    as00_params,
    synthesize,
    synthesize_spectrum,
    target_fas,
)
from eqhazard.stochastic.duration_model import BooreDuration
from eqhazard.stochastic.path import BoorePath, PiecewiseSpreading, power_law_q
from eqhazard.stochastic.site_amp import DiminutionSite, unit_amplification
from eqhazard.stochastic.source_spectrum import BruneSource, as00_corners
from eqhazard.stochastic.spectral import Normalization, energy_from_spectrum, fourier_transform, rfft_grid
from eqhazard.stochastic.windows import SaragoniHart
from eqhazard.testing.tolerances import (
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
    assert_statistical,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.unit

DT = 0.0125  # test design parameters
N = 64


class _Src(AbstractSourceSpectrum):
    """Double: ``E_s(f) = s0 / (1 + f / fc)`` and duration corner ``fc``."""

    s0: Float[Array, ""]
    fc: Float[Array, ""]

    def displacement(self, f):
        return self.s0 / (1.0 + f / self.fc)

    def duration_corner(self):
        return self.fc


class _Path(AbstractPath):
    """Double: ``P = exp(-k f R)``."""

    k: Float[Array, ""]

    def __call__(self, f, r_km):
        return jnp.exp(-self.k * f * r_km)


class _Site(AbstractSite):
    """Double: ``G = g0 + f``."""

    g0: Float[Array, ""]

    def __call__(self, f):
        return self.g0 + f


class _Dur(AbstractDuration):
    """Double: ``T_gm = c / fc + R / v``."""

    c: Float[Array, ""]
    v: Float[Array, ""]

    def __call__(self, fc, r_km):
        return self.c / fc + r_km / self.v


class _Win(AbstractWindow):
    """Double: ``w = exp(-t / T_gm)``."""

    def __call__(self, t, t_gm):
        return jnp.exp(-t / t_gm)


def _params(dtype=jnp.float64, r=20.0):
    c = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    return BooreParams(
        source=_Src(c(2.0e-3), c(0.8)),
        path=_Path(c(0.004)),
        site=_Site(c(0.5)),
        duration=_Dur(c(1.5), c(40.0)),
        window=_Win(),
        r_km=c(r),
    )


def _keys(n=3, seed=7, comp=0):
    base = jax.random.key(seed)
    return jax.vmap(lambda r: record_key(base, r, comp))(jnp.arange(n))


def test_target_fas_matches_numpy_rebuild_of_eq1_and_vanishes_at_dc():
    """E11: ``A = (2 pi f)^2 E P G`` equals the NumPy product of the double components at round-off; ``A(0) = 0``.

    Mutant that must fail: omitting the ``(2 pi f)^2`` factor changes every bin by orders of magnitude.
    """
    p = _params()
    f = np.asarray(rfft_grid(N, DT))
    want = (2 * np.pi * f) ** 2 * (2.0e-3 / (1 + f / 0.8)) * np.exp(-0.004 * f * 20.0) * (0.5 + f)
    got = np.asarray(target_fas(p, jnp.asarray(f)))
    assert_array_roundoff(got, want, n_ops=12, dtype="float64", label="E11 target FAS vs NumPy eq (1)")
    assert got[0] == 0.0


def test_spectrum_is_target_times_normalized_noise_and_time_series_transforms_back():
    """E16: ``dt DFT(a) = X`` and E3 (Parseval) hold at round-off for the synthesized record; shape ``(record, N)``.

    The spectrum is rebuilt in the test from the window of the double components and ``rfft`` of the noise drawn
    with the same key, normalized by ``S = sum nu^2`` (realization): the E14 and E15 recipe written out again.
    """
    p = _params()
    keys = _keys(3)
    x = synthesize_spectrum(p, keys, capacity=N, dt=DT, normalization="realization")
    a = synthesize(p, keys, capacity=N, dt=DT, normalization="realization")
    assert a.shape == (3, N)
    assert x.shape == (3, N // 2 + 1)
    t = np.arange(N) * DT
    t_gm = 1.5 / 0.8 + 20.0 / 40.0
    w = np.exp(-t / t_gm)
    f = np.asarray(rfft_grid(N, DT))
    amp = np.asarray(target_fas(p, jnp.asarray(f)))
    for i in range(3):
        xi = np.asarray(jax.random.normal(keys[i], (N,), dtype=jnp.float64))
        nu = w * xi
        want = amp * np.fft.rfft(nu) / np.sqrt(np.sum(nu**2))
        assert_array_roundoff(np.asarray(x[i]), want, n_ops=8 * N, dtype="float64", label="E16 X = A N~ rebuild")
    back = fourier_transform(a, DT)
    scale = float(jnp.max(jnp.abs(x)))
    assert_array_roundoff(np.asarray(back), np.asarray(x), n_ops=8 * N, dtype="float64", label="E16 dt DFT(a) = X")
    e_t = DT * np.sum(np.asarray(a) ** 2, axis=-1)
    e_f = np.asarray(energy_from_spectrum(x, N, DT))
    for i in range(3):
        assert_roundoff(e_t[i] - e_f[i], scale=float(e_f[i]), n_ops=8 * N, dtype="float64", label="E3 Parseval")
    assert scale > 0.0


# ---------------------------------------------------------------------------------------------------------
# Generator (wave 2): real components with test design parameters
# ---------------------------------------------------------------------------------------------------------
CAP, SDT = 128, 0.02  # capacity (even) and sample interval [s], test design values


def _real(dtype=jnp.float64, r=25.0, **over):
    c = lambda x: jnp.asarray(x, dtype)  # noqa: E731
    src = BruneSource(*(c(v) for v in (3.0e18, 2.0e7, 3300.0, 2700.0, 0.55, 0.7, 1.9, 1.5, 5.3e6)))
    path = BoorePath(PiecewiseSpreading(c([40.0]), c([0.5]), c(1.5)), power_law_q(c(180.0), c(0.5), c(3500.0)))
    site = DiminutionSite(unit_amplification(dtype), c(0.03), c(jnp.inf))
    dur = BooreDuration(c(0.5), c([0.0]), c([0.0]), c(0.05))
    win = SaragoniHart(c(0.2), c(0.05), c(0.5), c(0.01))
    p = BooreParams(src, path, site, dur, win, c(r))
    return _replace(p, over)


def _replace(p, over):
    """Return ``p`` with the named top-level fields replaced."""
    for name, value in over.items():
        p = eqx.tree_at(lambda q, name=name: getattr(q, name), p, value)
    return p


def _sim(chunk=2, comps=("H1", "H2"), norm: Normalization = "realization", dt=SDT):
    return BoorePointSimulator(dt=dt, components=comps, normalization=norm, chunk_size=chunk)


def test_simulate_returns_tagged_motion_with_config_hash_and_expected_shapes():
    """E16, E18, E19: shape ``(n, component, capacity)``, SYNTHETIC_STOCHASTIC, hash of ``config``, distance."""
    p, sim = _real(), _sim()
    m = sim.simulate(p, jax.random.key(3), n=5, capacity=CAP)
    assert isinstance(m, Motion)
    assert m.acc.shape == (5, 2, CAP)
    assert m.provenance is Provenance.SYNTHETIC_STOCHASTIC
    assert m.components == ("H1", "H2")
    assert m.config_hash == config_hash(sim.config(p, capacity=CAP))
    assert m.distances == (("rhyp", 25.0),)
    assert_roundoff(float(m.dt) - SDT, scale=SDT, n_ops=2, dtype="float64", label="dt carried")
    assert bool(jnp.all(m.n_valid == CAP))
    assert bool(jnp.all(jnp.isfinite(m.acc)))


def test_same_key_is_bitwise_reproducible_and_keys_records_components_differ():
    """E18: identical (config, key) gives identical bits; another key, record or component gives different samples."""
    p, sim = _real(), _sim()
    a = np.asarray(sim.simulate(p, jax.random.key(3), n=3, capacity=CAP).acc)
    b = np.asarray(sim.simulate(p, jax.random.key(3), n=3, capacity=CAP).acc)
    c = np.asarray(sim.simulate(p, jax.random.key(4), n=3, capacity=CAP).acc)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a[0], a[1])
    assert not np.array_equal(a[:, 0], a[:, 1])


def test_regenerate_gives_the_record_of_simulate_bitwise_including_the_partial_last_chunk():
    """E18, R5: ``regenerate(store, hash, key, r)`` equals record ``r`` of ``simulate`` (n=5, chunk 2)."""
    p, sim = _real(), _sim(chunk=2)
    key = jax.random.key(11)
    m = sim.simulate(p, key, n=5, capacity=CAP)
    store = ConfigStore()
    h = store.register(sim.config(p, capacity=CAP))
    assert h == m.config_hash
    for r in range(5):
        one = sim.regenerate(store, h, key, r)
        assert one.acc.shape == (2, CAP)
        assert np.array_equal(np.asarray(one.acc), np.asarray(m.acc[r])), f"record {r}"
        assert one.config_hash == h
        assert one.provenance is Provenance.SYNTHETIC_STOCHASTIC


def test_config_hash_is_sensitive_to_one_ulp_of_a_parameter_and_to_every_static_choice():
    """E19: one ulp in any parameter leaf, dt, capacity, chunk size, components or normalization changes the hash."""
    p, sim = _real(), _sim()
    h0 = config_hash(sim.config(p, capacity=CAP))
    assert h0 == config_hash(sim.config(_real(), capacity=CAP))
    bumped = np.nextafter(25.0, 26.0)
    assert config_hash(sim.config(_real(r=float(bumped)), capacity=CAP)) != h0
    deep = eqx.tree_at(lambda q: q.path.attenuation.q1, p, jnp.asarray(np.nextafter(180.0, 181.0)))
    assert config_hash(sim.config(deep, capacity=CAP)) != h0
    for other in (
        _sim(dt=float(np.nextafter(SDT, 1.0))),
        _sim(chunk=3),
        _sim(comps=("H1",)),
        _sim(norm="expected"),
    ):
        assert config_hash(other.config(p, capacity=CAP)) != h0
    assert config_hash(sim.config(p, capacity=CAP + 2)) != h0


def test_params_survive_the_config_round_trip_exactly():
    """E19: the parameters rebuilt from the stored config equal the originals bit for bit (float64 and float32)."""
    for dtype in (jnp.float64, jnp.float32):
        p, sim = _real(dtype), _sim()
        store = ConfigStore()
        h = store.register(sim.config(p, capacity=CAP))
        key = jax.random.key(2)
        m = sim.simulate(p, key, n=2, capacity=CAP)
        assert m.acc.dtype == dtype
        assert np.array_equal(np.asarray(sim.regenerate(store, h, key, 1).acc), np.asarray(m.acc[1]))


def test_simulate_rejects_invalid_inputs_and_transformations():
    """Validity: odd capacity, ``n < 1``, ``r_km <= 0`` and a traced parameter raise ``ValueError``."""
    p, sim = _real(), _sim()
    key = jax.random.key(0)
    with pytest.raises(ValueError, match="capacity"):
        sim.simulate(p, key, n=1, capacity=CAP + 1)
    with pytest.raises(ValueError, match="n must"):
        sim.simulate(p, key, n=0, capacity=CAP)
    with pytest.raises(ValueError, match="r_km"):
        sim.simulate(_real(r=-1.0), key, n=1, capacity=CAP)
    with pytest.raises(ValueError, match="tracer"):
        jax.jit(lambda q: sim.simulate(q, key, n=1, capacity=CAP).acc)(p)
    with pytest.raises(ValueError, match="chunk_size"):
        _sim(chunk=0)
    with pytest.raises(TypeCheckError):  # the Literal annotation is enforced at call time
        _sim(norm="bogus")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="dt"):
        _sim(dt=0.0)
    with pytest.raises(ValueError, match="components"):
        _sim(comps=())
    store = ConfigStore()
    h = store.register(sim.config(p, capacity=CAP))
    with pytest.raises(ValueError, match="chunk_size"):
        _sim(chunk=3).regenerate(store, h, key, 0)
    with pytest.raises(ValueError, match="record"):
        sim.regenerate(store, h, key, -1)


# ---------------------------------------------------------------------------------------------------------
# Statistics (E17), AD (jvp, vjp), as00_params structure
# ---------------------------------------------------------------------------------------------------------
N_REC, N_BANDS = 4000, 8  # test design sample count and number of frequency bands
DELTA_BIAS = 0.1  # E31 resolution: a 10 % bias in E|X|^2 / A^2 must be resolvable


@pytest.mark.parametrize("normalization", ["realization", "expected"])
def test_expected_squared_fas_equals_target_squared_in_every_band(normalization):
    """E17: ``E|X_k|^2 = A_k^2`` through the generator's own spectrum; band means over 4000 records, 8 bands.

    Each record contributes the mean over a band of ``|X_k|^2 / A_k^2`` (the independent rebuild of the target is the
    ``target_fas`` double of eq (1)); the bands avoid DC (``A = 0``). The E31 guard checks that a 10 % bias is
    resolvable at the observed SE. Mutant that must fail: dividing by a one-sided mean instead of E15 biases the DC and
    Nyquist bins (covered in ``test_spectral``); here a missing ``A`` factor in ``X`` would give ratios far from 1.
    """
    p = _params()
    base = jax.random.key(5)
    keys = jax.vmap(lambda r: record_key(base, r, 0))(jnp.arange(N_REC))
    x = synthesize_spectrum(p, keys, capacity=N, dt=DT, normalization=normalization)
    a = target_fas(p, rfft_grid(N, DT))
    ratio = np.asarray(jnp.abs(x[:, 1:-1]) ** 2 / a[1:-1] ** 2)  # bins 1 .. N/2 - 1 (DC and Nyquist excluded)
    bands = np.array_split(np.arange(ratio.shape[1]), N_BANDS)
    for j, idx in enumerate(bands):
        sample = ratio[:, idx].mean(axis=1)
        label = f"E17 {normalization} band {j}"
        assert_statistical(sample, target=1.0, label=label)
        se = float(sample.std(ddof=1) / np.sqrt(sample.size))
        assert_positive([DELTA_BIAS - 5.0 * se], scale=1.0, label=f"E31 guard {label}")


def test_synthesize_is_differentiable_with_matching_jvp_vjp_and_second_order_taylor_remainder():
    """AD: jvp and vjp of ``sum a^2`` agree (adjoint identity) and the Taylor remainders have slopes 1 and 2.

    Differentiated in the distance ``r_km`` (enters the path, the duration and so the window) and in ``kappa0``.
    """
    keys = _keys(2, seed=1)
    base = _real()

    def loss(r, kappa):
        p = eqx.tree_at(lambda q: (q.r_km, q.site.kappa0), base, (r, kappa))
        a = synthesize(p, keys, capacity=CAP, dt=SDT, normalization="realization")
        return jnp.sum(a**2)

    r0, k0 = jnp.asarray(25.0), jnp.asarray(0.03)
    f0 = float(loss(r0, k0))
    jv = float(jax.jvp(loss, (r0, k0), (jnp.asarray(1.0), jnp.asarray(0.0)))[1])
    gr = float(jax.grad(loss, argnums=0)(r0, k0))
    assert_roundoff(jv - gr, scale=abs(gr), n_ops=64, dtype="float64", label="jvp = vjp (r_km)")
    for name, dr, dk, d in (("r_km", 1.0, 0.0, jv), ("kappa0", 0.0, 1.0, float(jax.grad(loss, argnums=1)(r0, k0)))):
        hs = [1.0e-3 / 2**j for j in range(6)]
        diff = [float(loss(r0 + h * dr, k0 + h * dk)) - f0 for h in hs]
        r0s = [abs(v) for v in diff]
        r1s = [abs(v - h * d) for v, h in zip(diff, hs, strict=True)]
        assert_taylor_slopes(hs, r0s, r1s, scale=abs(f0), label=f"Taylor sum a^2 in {name}")


_TABLE3 = np.array(  # test design layout of as00_corners (intercept, slope, m_ref per row; row 6 branch magnitude)
    [
        [0.9, -0.4, 0.0],
        [1.5, -0.3, 0.0],
        [-0.05, 0.0, 0.0],
        [1.2, -0.5, 2.4],
        [1.2, -0.5, 2.4],
        [0.0, 0.0, 0.0],
        [2.4, 0, 0],
    ]
)
_TABLE4 = {  # test design values in the units of TABLE4_KEYS (NOT the printed Table 4)
    "rho_s": 2.8, "beta_s": 3.5, "V": 0.7, "R_tp": 0.55, "F": 2.0, "R0": 1.0, "R1": 70.0, "p1": 0.5,
    "Q0": 600.0, "eta": 0.4, "c_Q": 3.6, "c_s": 0.6, "slope": 0.08, "f_max": 40.0, "kappa0": 0.03,
}  # fmt: skip


def test_as00_params_builds_the_documented_structure_from_a_table4_mapping():
    """E7 to E12: corners from ``as00_corners``, unit conversions through ``core.units``, one hinge, power-law Q."""
    m, m0, r = jnp.asarray(6.0), jnp.asarray(1.0e18), jnp.asarray(30.0)
    p = as00_params(
        m0, m, r, table4=_TABLE4, table3=jnp.asarray(_TABLE3), site=unit_amplification(jnp.float64), window=_win_sh()
    )
    fa, fb, eps = as00_corners(m, jnp.asarray(_TABLE3))
    assert float(p.source.f_a) == float(fa)
    assert float(p.source.f_b) == float(fb)
    assert float(p.source.eps_s) == float(eps)
    assert_roundoff(float(p.source.rho) - 2800.0, scale=2800.0, n_ops=4, dtype="float64", label="g/cm^3 to kg/m^3")
    assert_roundoff(float(p.source.beta) - 3500.0, scale=3500.0, n_ops=4, dtype="float64", label="km/s to m/s")
    assert_roundoff(float(p.path.attenuation.c_q) - 3600.0, scale=3600.0, n_ops=4, dtype="float64", label="c_Q")
    assert np.asarray(p.path.spreading.hinges_km).tolist() == [70.0]
    assert np.asarray(p.path.spreading.exponents).tolist() == [0.5]
    f = jnp.asarray([0.3, 1.0, 5.0])
    q_want = 600.0 * np.asarray(f) ** 0.4
    assert_array_roundoff(np.asarray(p.path.attenuation.q(f)), q_want, n_ops=8, dtype="float64", label="Q = Q0 f^eta")
    t_gm = float(p.duration(p.source.duration_corner(), r))
    assert_roundoff(t_gm - (0.6 / float(fa) + 0.08 * 30.0), scale=t_gm, n_ops=8, dtype="float64", label="E12 T_gm")
    assert float(p.r_km) == 30.0
    a = target_fas(p, rfft_grid(N, DT))
    assert bool(jnp.all(jnp.isfinite(a)))
    assert float(a[0]) == 0.0
    with pytest.raises(KeyError, match="kappa0"):
        as00_params(
            m0,
            m,
            r,
            table4={k: v for k, v in _TABLE4.items() if k != "kappa0"},
            table3=jnp.asarray(_TABLE3),
            site=unit_amplification(jnp.float64),
            window=_win_sh(),
        )


def _win_sh():
    return SaragoniHart(*(jnp.asarray(v) for v in (0.2, 0.05, 0.5, 0.01)))


def test_registry_entry_exists_and_its_smoke_case_passes_the_seed_reproducibility_checker():
    """R9: registered under the contract key, claims exactly ``seed_reproducibility``, reads no reference."""
    from eqhazard import registry
    from eqhazard.testing.invariants import CATALOG

    (entry,) = [e for e in registry.ALL if e.metadata.key == "stochastic.boore_point"]
    assert entry.metadata.family == "stochastic"
    assert entry.metadata.invariants == frozenset({"seed_reproducibility"})
    assert entry.metadata.reference_keys == ()
    assert entry.metadata.ad_modes == frozenset({"jvp", "vjp"})
    assert isinstance(entry.factory(), BoorePointSimulator)
    case = entry.smoke_case()["seed_reproducibility"]
    out = CATALOG["seed_reproducibility"](entry, case)
    assert out["n_samples"] == 4 * 2 * 128
    assert case.generate(case.config_hash, case.key).config_hash == case.config_hash
