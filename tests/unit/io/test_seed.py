"""miniSEED reader (``eqhazard.io.seed``, P01-C03, contract 3.4 and R11).

NOT VERIFIED AGAINST REAL OBSPY. ObsPy is an optional extra and is not installed here. These tests inject a FAKE
``obspy`` module whose ``read`` returns duck-typed traces (``.data``, ``.stats.delta``, ``.stats.npts``,
``.stats.network``, ``.stats.station``, ``.stats.channel``) and check the reader's own logic: component and station
naming, unit conversion with ``core.units`` at round-off, explicit provenance, the synthetic-looking guard and the
ImportError that names ``eqhazard[seed]``. All sample values are fixture data written for these tests, not records.
"""

import inspect
import sys
import types
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core.units import convert_acceleration
from eqhazard.io import seed
from eqhazard.motion.provenance import Provenance, rank
from eqhazard.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

TAGS = tuple(Provenance)
LOW_RANK = tuple(t for t in TAGS if rank(t) < rank(Provenance.SYNTHETIC_PHYSICS))
SAFE = Provenance.SYNTHETIC_STOCHASTIC

DATA_E = [0.5, -1.25, 3.0, 4.5, -2.0, 0.125]
DATA_N = [1.5, 2.25, -3.0, 0.75, 8.0, -0.5]


def _trace(data, channel, *, delta=0.01, npts=None, network="XX", station="TEST"):
    stats = SimpleNamespace(
        delta=delta, npts=len(data) if npts is None else npts, network=network, station=station, channel=channel
    )
    return SimpleNamespace(data=np.asarray(data, dtype=np.float64), stats=stats)


def _install_fake_obspy(monkeypatch, traces):
    calls: list[tuple[str, object]] = []

    def read(path, format=None):  # why: mirrors obspy.read's keyword
        calls.append((path, format))
        return list(traces)

    fake = types.ModuleType("obspy")
    fake.read = read  # type: ignore[attr-defined]  # why: test double
    monkeypatch.setitem(sys.modules, "obspy", fake)
    return calls


def test_traces_to_motion_fake_obspy(request):
    """Duck-typed traces stack into a 2-component Motion in m/s^2 (fake obspy; not verified against real obspy)."""
    traces = [_trace(DATA_E, "HNE"), _trace(DATA_N, "HNN")]
    m = seed.traces_to_motion(traces, provenance=SAFE, units="cm/s^2", capacity=9, source="file:mseed:x.mseed")
    assert m.provenance is SAFE
    assert m.units == "m/s^2"
    assert m.components == ("HNE", "HNN")
    assert m.station == "XX.TEST"
    assert m.source == "file:mseed:x.mseed"
    assert m.acc.shape == (2, 9)
    assert int(m.n_valid) == 6
    assert float(m.dt) == 0.01
    expected = np.asarray(convert_acceleration(jnp.asarray([DATA_E, DATA_N]), "cm/s^2", "m/s^2"))
    assert_array_roundoff(
        np.asarray(m.acc)[:, :6], expected, n_ops=2, dtype=np.float64, label=f"{request.node.name} acc (2, 6)"
    )
    assert np.all(np.asarray(m.acc)[:, 6:] == 0.0)


def test_read_mseed_with_fake_obspy(monkeypatch, tmp_path, request):
    """read_mseed calls obspy.read(path, format='MSEED') once and builds the source from the basename."""
    calls = _install_fake_obspy(monkeypatch, [_trace(DATA_E, "HNE")])
    path = tmp_path / "rec.mseed"
    m = seed.read_mseed(path, provenance=SAFE, units="m/s^2")
    assert calls == [(str(path), "MSEED")]
    assert m.source == "file:mseed:rec.mseed"
    assert m.acc.shape == (1, 6)
    assert_array_roundoff(
        np.asarray(m.acc)[0], np.asarray(DATA_E), n_ops=2, dtype=np.float64, label=f"{request.node.name} acc (6,)"
    )
    assert m.provenance is SAFE


def test_read_mseed_without_obspy_names_extra(monkeypatch, tmp_path):
    """With the import blocked, the ImportError tells the user which extra to install."""
    monkeypatch.setitem(sys.modules, "obspy", None)  # makes `import obspy` raise ImportError
    with pytest.raises(ImportError, match=r"eqhazard\[seed\]"):
        seed.read_mseed(tmp_path / "rec.mseed", provenance=SAFE, units="g")


@pytest.mark.parametrize("fn", [seed.read_mseed, seed.traces_to_motion])
def test_seed_readers_require_explicit_provenance(fn):
    """``provenance`` is keyword-only with no default in both public functions."""
    param = inspect.signature(fn).parameters["provenance"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is inspect.Parameter.empty


def test_read_mseed_omitted_provenance_is_a_type_error(tmp_path):
    """Omitting the tag fails before any file or import is touched."""
    with pytest.raises(TypeError):
        seed.read_mseed(tmp_path / "rec.mseed", units="g")  # type: ignore[call-arg]  # why: asserts it is mandatory


@pytest.mark.parametrize("tag", TAGS, ids=lambda t: t.name)
def test_traces_to_motion_guard_low_rank_tags(tag):
    """Synthetic-looking station text is refused for tags ranked below SYNTHETIC_PHYSICS (R17)."""
    traces = [_trace(DATA_E, "HNE", station="SIMULATED")]
    if tag in LOW_RANK:
        with pytest.raises(ValueError, match="synthetic-looking"):
            seed.traces_to_motion(traces, provenance=tag, units="m/s^2", capacity=None, source="file:mseed:x")
    else:
        m = seed.traces_to_motion(traces, provenance=tag, units="m/s^2", capacity=None, source="file:mseed:x")
        assert m.provenance is tag


def test_measured_tag_passes_through_for_clean_identifiers():
    """MEASURED is attached unchanged for identifiers that do not read as synthetic (the reader never infers)."""
    m = seed.traces_to_motion(
        [_trace(DATA_E, "HNE")],
        provenance=Provenance.MEASURED,
        units="m/s^2",
        capacity=None,
        source="file:mseed:x",
    )
    assert m.provenance is Provenance.MEASURED


def test_traces_to_motion_rejects_bad_input():
    """No traces, npts that disagrees with the data, unequal dt, duplicate channels, bad units, small capacity."""
    kw = {"provenance": SAFE, "units": "m/s^2", "capacity": None, "source": "file:mseed:x"}
    with pytest.raises(ValueError, match="no traces"):
        seed.traces_to_motion([], **kw)
    with pytest.raises(ValueError, match="npts"):
        seed.traces_to_motion([_trace(DATA_E, "HNE", npts=7)], **kw)
    with pytest.raises(ValueError, match="dt"):
        seed.traces_to_motion([_trace(DATA_E, "HNE"), _trace(DATA_N, "HNN", delta=0.02)], **kw)
    with pytest.raises(ValueError, match="component"):
        seed.traces_to_motion([_trace(DATA_E, "HNE"), _trace(DATA_N, "HNE")], **kw)
    with pytest.raises(ValueError, match="unknown acceleration unit"):
        seed.traces_to_motion([_trace(DATA_E, "HNE")], **{**kw, "units": "furlong/s^2"})
    with pytest.raises(ValueError, match="capacity"):
        seed.traces_to_motion([_trace(DATA_E, "HNE")], **{**kw, "capacity": 3})
