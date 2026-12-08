"""HDF5 round trip of ``Motion`` and ``MotionSuite`` (P01-C04, contract 2.9).

Law checked: the writer and reader are exact inverses. Every array leaf returns with equal dtype, shape and
bytes (so NaN padding and signed zeros survive), every static field returns equal, the provenance tag returns
as the same enum member, and the reader refuses tags ranked below ``SYNTHETIC_PHYSICS`` on synthetic-looking
text. No tolerance is involved (bitwise comparison) and no reference key is used.

Assumption about parallel work (worker W1): ``eqhazard.motion.motion.check_motion(motion) -> Motion`` and
``eqhazard.io._common.reject_synthetic_looking(texts, provenance, *, source)`` plus ``SYNTHETIC_TOKENS`` exist
with the contract signatures. Until W1 is merged, minimal doubles are injected into ``sys.modules`` below; once
the real modules exist the doubles are never installed and the tests run unchanged against the real code.
"""

import importlib
import json
import sys
import types
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import h5py
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given

from eqhazard.core.interfaces import Motion, MotionSuite
from eqhazard.motion.provenance import Provenance, mix, rank
from eqhazard.testing.strategies import _restore_random, synthetic_records  # why: same random-state guard


def _install_w1_doubles() -> None:
    """Inject minimal stand-ins for W1's modules when they are not importable yet (test-only)."""
    try:
        importlib.import_module("eqhazard.io._common")
    except ModuleNotFoundError:
        common = types.ModuleType("eqhazard.io._common")
        tokens = ("synthetic", "simulated", "simulation", "stochastic", "analytic:", "strategy:")

        def reject_synthetic_looking(texts: Any, provenance: Provenance, *, source: str) -> None:
            if rank(provenance) >= rank(Provenance.SYNTHETIC_PHYSICS):
                return
            for text in texts:
                if any(tok in text.lower() for tok in tokens):
                    raise ValueError(f"{source}: synthetic-looking text {text!r} under tag {provenance.name}")

        common.SYNTHETIC_TOKENS = tokens  # type: ignore[attr-defined]  # why: test double
        common.reject_synthetic_looking = reject_synthetic_looking  # type: ignore[attr-defined]  # why: test double
        sys.modules["eqhazard.io._common"] = common
    try:
        importlib.import_module("eqhazard.motion.motion")
    except ModuleNotFoundError:
        mod = types.ModuleType("eqhazard.motion.motion")

        def check_motion(motion: Motion) -> Motion:
            if len(motion.components) != motion.acc.shape[-2]:
                raise ValueError("component count mismatch")
            return motion

        mod.check_motion = check_motion  # type: ignore[attr-defined]  # why: test double
        sys.modules["eqhazard.motion.motion"] = mod


_install_w1_doubles()

from eqhazard.io import hdf5 as H  # noqa: E402  # why: must follow the test-double installation
from eqhazard.io._common import SYNTHETIC_TOKENS  # noqa: E402  # why: same

pytestmark = pytest.mark.unit

TAGS = tuple(Provenance)
LOW_RANK = tuple(t for t in TAGS if rank(t) < rank(Provenance.SYNTHETIC_PHYSICS))


@contextmanager
def mem_file() -> Iterator[h5py.File]:
    """Yield a fresh in-memory HDF5 file (no disk, no shared fixture across Hypothesis examples)."""
    with h5py.File(f"mem-{uuid.uuid4().hex}", "w", driver="core", backing_store=False) as f:
        yield f


def assert_identical_motion(a: Motion, b: Motion) -> None:
    """Assert bitwise equality of array leaves and equality of every static field."""
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        xa, ya = np.asarray(x), np.asarray(y)
        assert xa.dtype == ya.dtype
        assert xa.shape == ya.shape
        assert xa.tobytes() == ya.tobytes()
    assert b.provenance is a.provenance
    assert b.config_hash == a.config_hash
    assert (b.components, b.units, b.source, b.event, b.station, b.distances) == (
        a.components,
        a.units,
        a.source,
        a.event,
        a.station,
        a.distances,
    )


def _safe_text(tag: Provenance) -> st.SearchStrategy[str]:
    """Return text that survives HDF5 (no NUL, no surrogates); low-rank tags also avoid synthetic tokens."""
    text = st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"), max_size=24)
    if rank(tag) < rank(Provenance.SYNTHETIC_PHYSICS):
        return text.filter(lambda s: not any(tok in s.lower() for tok in SYNTHETIC_TOKENS))
    return text


@st.composite
@_restore_random
def drawn_motions(draw: Any, batch: tuple[int, ...] = ()) -> Motion:
    """Draw a Motion with metadata, distances, scale factors and padding (including NaN padding)."""
    n_time = draw(st.integers(min_value=8, max_value=64))
    dt = draw(st.floats(min_value=1e-4, max_value=0.1, allow_nan=False, allow_infinity=False))
    rec = draw(synthetic_records(n_time=n_time, dt=dt, n_components=draw(st.integers(1, 3))))
    tag = draw(st.sampled_from(TAGS))
    n_rec = int(np.prod(batch, dtype=int))
    base = np.asarray(rec.acc)
    acc = np.broadcast_to(base, (*batch, *base.shape)).copy()
    n_valid = np.asarray(
        draw(st.lists(st.integers(0, n_time), min_size=n_rec, max_size=n_rec)), dtype=np.int32
    ).reshape(batch)
    pad = draw(st.sampled_from([0.0, -0.0, 1.5, float("nan")]))
    keep = np.arange(n_time) < n_valid[..., None]
    acc = np.where(keep[..., None, :], acc, pad)
    scale = np.asarray(
        draw(st.lists(st.floats(1e-3, 1e3, allow_nan=False, allow_infinity=False), min_size=n_rec, max_size=n_rec))
    ).reshape(batch)
    fin = st.floats(allow_nan=False, allow_infinity=False)
    dist = tuple(draw(st.lists(st.tuples(_safe_text(tag), fin), max_size=3)))
    return Motion.create(
        jnp.asarray(acc),
        dt,
        provenance=tag,
        source=draw(_safe_text(tag)),
        n_valid=jnp.asarray(n_valid),
        scale_factor=jnp.asarray(scale),
        components=rec.components,
        event=draw(_safe_text(tag)),
        station=draw(_safe_text(tag)),
        distances=dist,
        config_hash=draw(st.text(alphabet="0123456789abcdef", max_size=64)),
    )


def _fixed_motion(tag: Provenance, *, batch: tuple[int, ...] = (), dtype: Any = np.float64, seed: int = 0) -> Motion:
    rng = np.random.default_rng(seed)
    n = 40
    acc = rng.standard_normal((*batch, 2, n)).astype(dtype)
    n_valid = np.full(batch, n - 7, dtype=np.int32)
    acc[..., n - 7 :] = 0
    return Motion.create(
        jnp.asarray(acc),
        0.01,
        provenance=tag,
        source=f"fixture:{tag.name}",
        n_valid=jnp.asarray(n_valid),
        scale_factor=jnp.asarray(rng.uniform(0.5, 2.0, size=batch).astype(dtype)),
        components=("H1", "H2"),
        event="Event, with comma",
        station="STA",
        distances=(("rrup", 12.5), ("rjb", 10.25)),
        config_hash="ab12",
    )


def _roundtrip(m: Motion) -> Motion:
    with mem_file() as f:
        H.write_motion(f, m)
        return H.read_motion(f)


@given(drawn_motions())
def test_motion_roundtrip_bitwise(m: Motion) -> None:
    """Write then read returns every field bitwise (contract 2.9), over drawn records and metadata."""
    assert_identical_motion(m, _roundtrip(m))


@given(drawn_motions(batch=(2, 3)))
def test_motion_roundtrip_bitwise_batched_hypothesis(m: Motion) -> None:
    """Same law for a batch of shape (2, 3) with per-record n_valid and scale factors."""
    assert_identical_motion(m, _roundtrip(m))


@pytest.mark.parametrize("batch", [(), (4,), (2, 3)])
def test_batched_motion_roundtrip(batch: tuple[int, ...]) -> None:
    """Unbatched, (4,) and (2, 3) batches keep shape, dtype and padding exactly."""
    m = _fixed_motion(Provenance.SYNTHETIC_PHYSICS, batch=batch)
    out = _roundtrip(m)
    assert out.acc.shape == (*batch, 2, 40)
    assert_identical_motion(m, out)


def test_float32_roundtrip() -> None:
    """float32 arrays return as float32 (no promotion), bitwise."""
    m = _fixed_motion(Provenance.SYNTHETIC_STOCHASTIC, batch=(3,), dtype=np.float32)
    assert m.acc.dtype == np.float32
    out = _roundtrip(m)
    assert out.acc.dtype == np.float32
    assert_identical_motion(m, out)


def test_empty_distances_and_empty_strings() -> None:
    """Zero distances and empty event, station, source and hash round trip (component names must be non-empty: IF-1)."""
    m = Motion.create(
        jnp.zeros((1, 5)),
        0.02,
        provenance=Provenance.SYNTHETIC_PHYSICS,
        source="",
        components=("H1",),
    )
    out = _roundtrip(m)
    assert out.distances == ()
    assert_identical_motion(m, out)


def test_suite_roundtrip_mixed_provenance() -> None:
    """A suite with one Motion per tag returns equal, with the same mix and selection order."""
    motions = tuple(_fixed_motion(t, seed=i) for i, t in enumerate(TAGS))
    suite = MotionSuite(motions=motions, selection=(("z", "last"), ("a", "first"), ("algo", "x, y")))
    with mem_file() as f:
        H.write_suite(f, suite)
        out = H.read_suite(f)
    assert jax.tree.structure(out) == jax.tree.structure(suite)
    assert out.selection == suite.selection
    assert out.provenance_mix() == suite.provenance_mix() == mix(TAGS)
    assert len(out.motions) == len(TAGS)
    for a, b in zip(suite.motions, out.motions, strict=True):
        assert_identical_motion(a, b)


def test_empty_suite_roundtrip() -> None:
    """A suite of no motions round trips."""
    suite = MotionSuite(motions=())
    with mem_file() as f:
        H.write_suite(f, suite)
        out = H.read_suite(f)
    assert out.motions == ()
    assert out.selection == ()


def test_file_path_roundtrip(tmp_path: Any) -> None:
    """A path (str and PathLike) target round trips; groups coexist; an open Group is accepted."""
    m = _fixed_motion(Provenance.SYNTHETIC_PHYSICS, batch=(2,))
    suite = MotionSuite(motions=(m, _fixed_motion(Provenance.SYNTHETIC_STOCHASTIC, seed=3)))
    p = tmp_path / "rec.h5"
    H.write_motion(p, m)
    H.write_motion(str(p), m, group="second")
    H.write_suite(p, suite)
    assert_identical_motion(m, H.read_motion(p))
    assert_identical_motion(m, H.read_motion(str(p), group="second"))
    out = H.read_suite(p)
    assert out.provenance_mix() == suite.provenance_mix()
    with h5py.File(p, "r") as f:
        assert_identical_motion(m, H.read_motion(f["suite/motions"], group="000000"))
        assert f["motion"].attrs["format"] == H.FORMAT_NAME
        assert int(f["motion"].attrs["format_version"]) == H.FORMAT_VERSION


def test_layout_matches_contract() -> None:
    """Datasets and attributes have the names and kinds of the contract table."""
    m = _fixed_motion(Provenance.SYNTHETIC_PHYSICS)
    with mem_file() as f:
        H.write_motion(f, m)
        g = f["motion"]
        assert set(g.keys()) == {
            "acc",
            "dt",
            "n_valid",
            "scale_factor",
            "components",
            "distances_names",
            "distances_values",
        }
        assert g["distances_values"].dtype == np.float64
        assert g["distances_values"].shape == (2,)
        assert g["acc"].shape == (2, 40)
        assert g.attrs["provenance"] == "SYNTHETIC_PHYSICS"
        assert set(g.attrs.keys()) == {
            "format",
            "format_version",
            "units",
            "provenance",
            "source",
            "event",
            "station",
            "config_hash",
        }


def test_missing_provenance_attr_raises() -> None:
    """A group without the provenance attribute is refused."""
    with mem_file() as f:
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        del f["motion"].attrs["provenance"]
        with pytest.raises(ValueError, match="provenance"):
            H.read_motion(f)


def test_unknown_provenance_name_raises() -> None:
    """A provenance name that is not a tag is refused (no silent default)."""
    with mem_file() as f:
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        f["motion"].attrs["provenance"] = "MEASURED_ISH"
        with pytest.raises(ValueError, match="MEASURED_ISH"):
            H.read_motion(f)


@pytest.mark.parametrize("bad", [0, 2, 99])
def test_unknown_format_version_raises(bad: int) -> None:
    """Any format_version other than FORMAT_VERSION is refused."""
    with mem_file() as f:
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        f["motion"].attrs["format_version"] = bad
        with pytest.raises(ValueError, match="format_version"):
            H.read_motion(f)


def test_unknown_format_name_raises() -> None:
    """A foreign format name is refused."""
    with mem_file() as f:
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        f["motion"].attrs["format"] = "something.else"
        with pytest.raises(ValueError, match="format"):
            H.read_motion(f)


def test_float64_without_x64_raises() -> None:
    """A float64 dataset cannot be read faithfully with jax_enable_x64 off: ValueError, not a silent downcast."""
    with mem_file() as f:
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        with jax.enable_x64(False), pytest.raises(ValueError, match="x64"):
            H.read_motion(f)
        assert jax.config.jax_enable_x64
        assert H.read_motion(f).acc.dtype == np.float64


def test_overwrite_protection() -> None:
    """An existing group is not replaced unless overwrite=True; the old data survives a refused write."""
    a = _fixed_motion(Provenance.SYNTHETIC_PHYSICS, seed=1)
    b = _fixed_motion(Provenance.SYNTHETIC_STOCHASTIC, seed=2)
    with mem_file() as f:
        H.write_motion(f, a)
        with pytest.raises(FileExistsError):
            H.write_motion(f, b)
        assert_identical_motion(a, H.read_motion(f))
        H.write_motion(f, b, overwrite=True)
        assert_identical_motion(b, H.read_motion(f))
        H.write_suite(f, MotionSuite(motions=(a, b)))
        with pytest.raises(FileExistsError):
            H.write_suite(f, MotionSuite(motions=(a,)))
        H.write_suite(f, MotionSuite(motions=(a,)), overwrite=True)
        assert len(H.read_suite(f).motions) == 1


def test_suite_mix_mismatch_raises() -> None:
    """The stored mix must equal the mix recomputed from the members."""
    suite = MotionSuite(
        motions=(_fixed_motion(Provenance.SYNTHETIC_PHYSICS), _fixed_motion(Provenance.SYNTHETIC_STOCHASTIC))
    )
    with mem_file() as f:
        H.write_suite(f, suite)
        stored = json.loads(f["suite"].attrs["provenance_mix"])
        assert stored == suite.provenance_mix()
        f["suite"].attrs["provenance_mix"] = json.dumps({"SYNTHETIC_PHYSICS": 2})
        with pytest.raises(ValueError, match="provenance_mix"):
            H.read_suite(f)


def test_suite_member_count_mismatch_raises() -> None:
    """n_motions must equal the number of member groups."""
    suite = MotionSuite(motions=(_fixed_motion(Provenance.SYNTHETIC_PHYSICS),))
    with mem_file() as f:
        H.write_suite(f, suite)
        f["suite"].attrs["n_motions"] = 2
        with pytest.raises(ValueError, match="n_motions"):
            H.read_suite(f)


@pytest.mark.parametrize("tag", LOW_RANK)
@pytest.mark.parametrize("src", ["analytic:harmonic", "strategy:band_limited", "Synthetic record"])
def test_stored_low_rank_tag_with_synthetic_source_raises(tag: Provenance, src: str) -> None:
    """A stored MEASURED, SCALED_MEASURED or SPECTRALLY_MATCHED tag on synthetic-looking source is not trusted."""
    with mem_file() as f:
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        g = f["motion"]
        g.attrs["provenance"] = tag.name
        g.attrs["source"] = src
        with pytest.raises(ValueError, match="synthetic"):
            H.read_motion(f)


@pytest.mark.parametrize("tag", [t for t in TAGS if t not in LOW_RANK])
def test_stored_high_rank_tag_with_synthetic_source_reads(tag: Provenance) -> None:
    """Synthetic tags may carry synthetic-looking source text."""
    m = Motion.create(
        jnp.zeros((1, 4)), 0.01, provenance=tag, source="analytic:harmonic", event="strategy:x", components=("C0",)
    )
    assert_identical_motion(m, _roundtrip(m))


@pytest.mark.parametrize("field", ["source", "event", "station"])
def test_guard_covers_event_and_station(field: str) -> None:
    """The guard reads source, event and station."""
    with mem_file() as f:
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        g = f["motion"]
        g.attrs["provenance"] = Provenance.MEASURED.name
        g.attrs[field] = "simulated shaking"
        with pytest.raises(ValueError, match="synthetic"):
            H.read_motion(f)


@pytest.mark.parametrize("bad", ["a\x00b", "\ud800"])
def test_writer_rejects_unrepresentable_text(bad: str) -> None:
    """HDF5 strings are NUL terminated: text with NUL or lone surrogates is refused at write time."""
    m = Motion.create(
        jnp.zeros((1, 4)), 0.01, provenance=Provenance.SYNTHETIC_PHYSICS, source="x", station=bad, components=("C0",)
    )
    with mem_file() as f:
        with pytest.raises(ValueError, match="station"):
            H.write_motion(f, m)
        assert "motion" not in f


def test_read_missing_group_and_dataset_raise() -> None:
    """A missing group and a missing dataset raise ValueError naming what is absent."""
    with mem_file() as f:
        with pytest.raises(ValueError, match="group"):
            H.read_motion(f)
        H.write_motion(f, _fixed_motion(Provenance.SYNTHETIC_PHYSICS))
        del f["motion"]["scale_factor"]
        with pytest.raises(ValueError, match="scale_factor"):
            H.read_motion(f)
