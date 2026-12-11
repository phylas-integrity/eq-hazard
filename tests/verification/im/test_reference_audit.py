"""Provenance audit of the Phase 02 intensity-measure reference keys (rule 1 derive-and-check, rule 2 definitions).

Law: each registry quote must say what the primary source prints and must agree with an independent derivation or
definition rebuilt here. Nothing is read from ``eqhazard`` except the registry through ``reference``.

- nigam_jennings1969: the printed Eqs (6d), (6e) (transcribed in the quote) equal the exact step of
  x'' + 2 beta w x' + w^2 x = -a(t) with piecewise-linear a, obtained by the matrix exponential of the augmented
  system at 50 digits (a derivation that shares no formula with the paper).
- boore2010_rotd: the quote's percentiles, angle span and rotation equation match the RotD definition used by E15.
- trifunac_brady1975: the quote's cut-off levels and retained fraction are consistent (5 + 90 + 5 per cent).
"""

import re
from decimal import Decimal

import mpmath as mp
import pytest
import sympy as sp

from eqhazard.testing.provenance import reference

pytestmark = pytest.mark.verification

DPS = 50
_B, _W, _DT = sp.symbols("b w dt", positive=True)
_FIELDS = ("a11", "a12", "a21", "a22", "b11", "b12", "b21", "b22")


def _printed_expressions(quote: str) -> dict[str, sp.Expr]:
    """Parse the transcribed Eqs (6d), (6e) from the registry quote (assignments separated by semicolons)."""
    assert "Derivation" in quote
    local = {"b": _B, "w": _W, "dt": _DT}
    for name in ("d", "E", "S", "C"):
        m = re.search(rf"(?:^|[\s:;]){name} = ([^;]+)", quote)
        assert m is not None, name
        local[name] = sp.sympify(m.group(1), locals=local)
    out = {}
    for name in _FIELDS:
        m = re.search(rf"\b{name} = ([^;]+)", quote)
        assert m is not None, name
        out[name] = sp.sympify(m.group(1), locals=local)
    return out


def _exact_step(beta: mp.mpf, w: mp.mpf, dt: mp.mpf) -> dict[str, mp.mpf]:
    """Exact step of x'' + 2 beta w x' + w^2 x = -a(t), a = c1 + c2 t, from exp(M dt) with z = (x, x', 1, t)."""

    def advance(x0, v0, c1, c2):
        M = mp.matrix(
            [
                [0, 1, 0, 0],
                [-(w**2), -2 * beta * w, -c1, -c2],
                [0, 0, 0, 0],
                [0, 0, 1, 0],
            ]
        )
        z = mp.expm(M * dt) * mp.matrix([x0, v0, 1, 0])
        return z[0], z[1]

    a11, a21 = advance(1, 0, 0, 0)
    a12, a22 = advance(0, 1, 0, 0)
    b11, b21 = advance(0, 0, 1, -1 / dt)  # a_i = 1, a_{i+1} = 0: c1 = a_i, c2 = (a_{i+1} - a_i) / dt
    b12, b22 = advance(0, 0, 0, 1 / dt)  # a_i = 0, a_{i+1} = 1
    return {
        "a11": a11, "a12": a12, "a21": a21, "a22": a22,
        "b11": b11, "b12": b12, "b21": b21, "b22": b22,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("beta", "theta"),
    [(0.0, 0.01), (0.02, 0.3), (0.05, 1.0), (0.2, 2.5), (0.5, 7.0), (0.05, 12.0)],
)
def test_nj_printed_equations_equal_exact_step(beta, theta):
    """Nigam and Jennings (1969) Eqs (6d), (6e) as transcribed in the registry equal exp(M dt) at 50 digits."""
    exprs = _printed_expressions(reference("nigam_jennings1969").quote)
    with mp.workdps(DPS):
        b, w = mp.mpf(beta), mp.mpf(2) * mp.pi
        dt = mp.mpf(theta) / w
        exact = _exact_step(b, w, dt)
        worst = mp.mpf(0)
        for name, expr in exprs.items():
            val = sp.lambdify((_B, _W, _DT), expr, modules="mpmath")(b, w, dt)
            worst = max(worst, abs(mp.re(val) - exact[name]))
        assert worst < mp.mpf(10) ** -40, worst


def test_nj_quote_has_all_eight_elements():
    """Every element of A and B is present and none collapses to a constant."""
    exprs = _printed_expressions(reference("nigam_jennings1969").quote)
    assert set(exprs) == set(_FIELDS)
    assert all(e.free_symbols >= {_B, _W} for e in exprs.values())


def test_boore_rotd_quote_matches_definition():
    """The quote carries RotD50, RotD100, the 180 degree rotation range and Eq (1) (key boore2010_rotd)."""
    ref = reference("boore2010_rotd")
    q = ref.quote
    assert sorted(set(re.findall(r"RotD(\d+)", q))) == ["100", "50"]
    assert "0° to one rotation-angle increment less than 180°" in q
    assert "a_ROT(t; θ) = a_1(t) cos(θ) + a_2(t) sin(θ)" in q
    assert "the spectral maximum over all rotation angles" in q
    assert ref.value == 180.0 and ref.units == "deg"


def test_trifunac_brady_quote_levels():
    """5 per cent and 95 per cent cut-offs, 90 per cent retained (key trifunac_brady1975)."""
    ref = reference("trifunac_brady1975")
    q = ref.quote
    levels = sorted({Decimal(x) for x in re.findall(r"(\d+) per cent", q)})
    assert levels == [Decimal(5), Decimal(90), Decimal(95)]
    assert Decimal(90) == Decimal(95) - Decimal(5)
    assert Decimal(str(ref.value)) == Decimal(90) and ref.units == "%"
