"""Provenance combination rules (KICKOFF non-negotiable 5; criterion P01-C02 groundwork).

Checks the algebra of ``eqhazard.motion.provenance.combine`` (idempotent, commutative, associative, never
launders a synthetic tag) and the documented mixed-suite results. No reference key (definitional).
"""

import itertools

import pytest

from eqhazard.motion.provenance import Provenance, after_scaling, combine, mix, rank

pytestmark = pytest.mark.unit

P = Provenance
ALL = tuple(Provenance)


def test_rank_is_total_order_from_measured_to_synthetic():
    """Rank orders the five tags 0..4 from MEASURED to SYNTHETIC_STOCHASTIC."""
    assert [rank(t) for t in ALL] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("t", ALL, ids=lambda t: t.name)
def test_combine_idempotent(t):
    """combine(t, t) = t."""
    assert combine(t, t) is t
    assert combine(t) is t


@pytest.mark.parametrize(("a", "b"), list(itertools.product(ALL, ALL)), ids=lambda t: t.name)
def test_combine_commutative_and_never_launders(a, b):
    """Combine is symmetric and never less synthetic than either argument."""
    assert combine(a, b) is combine(b, a)
    assert rank(combine(a, b)) >= max(rank(a), rank(b))


@pytest.mark.parametrize("abc", list(itertools.product(ALL, ALL, ALL)), ids=str)
def test_combine_associative(abc):
    """combine(combine(a, b), c) = combine(a, combine(b, c))."""
    a, b, c = abc
    assert combine(combine(a, b), c) is combine(a, combine(b, c)) is combine(a, b, c)


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ((P.MEASURED, P.SCALED_MEASURED), P.SCALED_MEASURED),
        ((P.MEASURED, P.SPECTRALLY_MATCHED), P.SPECTRALLY_MATCHED),
        ((P.SCALED_MEASURED, P.SPECTRALLY_MATCHED), P.SPECTRALLY_MATCHED),
        ((P.MEASURED, P.SYNTHETIC_PHYSICS), P.SYNTHETIC_PHYSICS),
        ((P.SPECTRALLY_MATCHED, P.SYNTHETIC_PHYSICS), P.SYNTHETIC_PHYSICS),
        ((P.SYNTHETIC_PHYSICS, P.SYNTHETIC_STOCHASTIC), P.SYNTHETIC_STOCHASTIC),
        ((P.MEASURED, P.SYNTHETIC_STOCHASTIC), P.SYNTHETIC_STOCHASTIC),
    ],
    ids=str,
)
def test_documented_mixed_results(tags, expected):
    """The mixed-suite results listed in the module docstring."""
    assert combine(*tags) is expected


def test_combine_rejects_empty_and_non_tags():
    """combine() needs at least one Provenance."""
    with pytest.raises(ValueError, match="at least one"):
        combine()
    with pytest.raises(TypeError):
        combine("MEASURED")  # type: ignore[arg-type]  # why: a bare tag, not a sequence, must raise


def test_after_scaling():
    """MEASURED becomes SCALED_MEASURED; every other tag is unchanged."""
    assert after_scaling(P.MEASURED) is P.SCALED_MEASURED
    for t in ALL[1:]:
        assert after_scaling(t) is t


def test_mix_counts_in_scale_order_and_omits_absent():
    """Mix reports every present tag, in scale order, with counts."""
    out = mix([P.SYNTHETIC_STOCHASTIC, P.MEASURED, P.MEASURED])
    assert out == {"MEASURED": 2, "SYNTHETIC_STOCHASTIC": 1}
    assert list(out) == ["MEASURED", "SYNTHETIC_STOCHASTIC"]
    assert mix([]) == {}
