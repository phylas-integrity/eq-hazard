"""IF-8: stress, density and velocity conversions of ``eqhazard.core.units`` (contract phase-08 2.10; W0a).

Equations: the SI and CGS unit definitions only (1 bar = 10^5 Pa by definition, 1 MPa = 10^6 Pa, 1 g = 10^-3 kg and
1 cm^3 = 10^-6 m^3, 1 km = 10^3 m, 1 cm = 10^-2 m); the prefix and definition exponents are named below so that no
literal factor is typed. Reference key: none read (DECISIONS-08 D2: these are exact definitional unit factors in
``units.py``, not registry values). Moment and moment magnitude are Phase 04 IF-04b (``test_units_source.py``) and are
neither defined nor tested here.
"""

import ast
import pathlib
from decimal import Decimal
from fractions import Fraction

import jax
import jax.numpy as jnp
import pytest

from eqhazard.core import units
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[3]
_BAR_EXP = 5  # one bar is 10^5 pascal by definition
_MEGA_EXP = 6  # SI prefix mega
_G_EXP = -3  # one gram is 10^-3 kilogram
_CM3_EXP = -6  # one cubic centimetre is 10^-6 cubic metre
_KM_EXP = 3  # one kilometre is 10^3 metre
_CM_EXP = -2  # one centimetre is 10^-2 metre


def _f(exponent: int) -> float:
    return float(Decimal(10) ** exponent)


def test_unit_tuples_and_membership():
    """The IF-8 unit tuples exist with the spellings shared with Phase 08; velocity keeps its Phase 02 tuple."""
    assert units.STRESS_UNITS == ("Pa", "bar", "MPa")
    assert units.DENSITY_UNITS == ("kg/m^3", "g/cm^3")
    assert units.VELOCITY_CONVERSION_UNITS == ("m/s", "km/s", "cm/s")
    assert units.VELOCITY_UNITS == ("m/s",)  # Phase 02 (IR-1) tuple, unchanged: IM units are read as VELOCITY_UNITS[0]
    for name in ("STRESS_UNITS", "DENSITY_UNITS", "VELOCITY_CONVERSION_UNITS", "convert_stress", "convert_density",
                 "convert_velocity"):  # fmt: skip
        assert name in units.__all__


def test_stress_conversion_uses_the_bar_and_mega_definitions():
    """Bar -> Pa multiplies by 10^5, MPa -> Pa by 10^6, bar -> MPa by 10^-1; round trips are the identity."""
    x = jnp.asarray([0.5, 30.0, 175.0])
    bar, mega = _f(_BAR_EXP), _f(_MEGA_EXP)
    assert_array_roundoff(units.convert_stress(x, "bar", "Pa"), x * bar, n_ops=2, dtype=x.dtype, label="bar->Pa")
    assert_array_roundoff(units.convert_stress(x, "Pa", "bar"), x / bar, n_ops=2, dtype=x.dtype, label="Pa->bar")
    assert_array_roundoff(units.convert_stress(x, "MPa", "Pa"), x * mega, n_ops=2, dtype=x.dtype, label="MPa->Pa")
    assert_array_roundoff(
        units.convert_stress(x, "bar", "MPa"), x * (bar / mega), n_ops=4, dtype=x.dtype, label="bar->MPa"
    )
    back = units.convert_stress(units.convert_stress(x, "bar", "MPa"), "MPa", "bar")
    assert_array_roundoff(back, x, n_ops=8, dtype=x.dtype, label="stress round trip")
    assert units.convert_stress(x, "bar", "bar") is x
    with pytest.raises(ValueError, match="unknown stress unit"):
        units.convert_stress(x, "psi", "Pa")
    with pytest.raises(ValueError, match="unknown stress unit"):
        units.convert_stress(x, "Pa", "psi")


def test_density_conversion_is_gram_per_cubic_centimetre_definition():
    """G/cm^3 -> kg/m^3 multiplies by 10^-3 / 10^-6 = 10^3 (one gram, one cubic centimetre); round trip to round-off."""
    rho = jnp.asarray([1.0, 2.7, 3.3])
    f = float(Decimal(10) ** (_G_EXP - _CM3_EXP))
    assert_array_roundoff(
        units.convert_density(rho, "g/cm^3", "kg/m^3"), rho * f, n_ops=2, dtype=rho.dtype, label="g/cm3->kg/m3"
    )
    back = units.convert_density(units.convert_density(rho, "g/cm^3", "kg/m^3"), "kg/m^3", "g/cm^3")
    assert_array_roundoff(back, rho, n_ops=4, dtype=rho.dtype, label="density round trip")
    assert units.convert_density(rho, "kg/m^3", "kg/m^3") is rho
    with pytest.raises(ValueError, match="unknown density unit"):
        units.convert_density(rho, "lb/ft^3", "kg/m^3")


def test_velocity_conversion_uses_the_si_prefixes():
    """Km/s -> m/s multiplies by 10^3; cm/s -> m/s divides by 100 (correctly rounded); km/s -> cm/s by 10^5."""
    v = jnp.asarray([0.35, 3.5, 4.2])
    assert_array_roundoff(
        units.convert_velocity(v, "km/s", "m/s"), v * _f(_KM_EXP), n_ops=2, dtype=v.dtype, label="km/s->m/s"
    )
    assert_array_roundoff(
        units.convert_velocity(v, "km/s", "cm/s"),
        v * _f(_KM_EXP - _CM_EXP),
        n_ops=2,
        dtype=v.dtype,
        label="km/s->cm/s",
    )
    got = units.convert_velocity(v, "cm/s", "m/s")
    exact = jnp.asarray([float(Fraction(float(e)) / int(_f(-_CM_EXP))) for e in v])  # one correctly rounded division
    assert bool(jnp.all(got == exact)), (got, exact)
    back = units.convert_velocity(units.convert_velocity(v, "km/s", "cm/s"), "cm/s", "km/s")
    assert_array_roundoff(back, v, n_ops=4, dtype=v.dtype, label="velocity round trip")
    assert units.convert_velocity(v, "m/s", "m/s") is v
    with pytest.raises(ValueError, match="unknown velocity unit"):
        units.convert_velocity(v, "mph", "m/s")


def test_conversions_keep_dtype_and_are_linear_with_the_expected_slope():
    """Float32 stays float32; the derivative of every conversion is its factor in forward and reverse mode."""
    x32 = jnp.ones(3, jnp.float32)
    assert units.convert_stress(x32, "bar", "Pa").dtype == jnp.float32
    assert units.convert_density(x32, "g/cm^3", "kg/m^3").dtype == jnp.float32
    assert units.convert_velocity(x32, "km/s", "cm/s").dtype == jnp.float32
    x = jnp.asarray(3.0)
    cases = [
        (units.convert_stress, "bar", "Pa", _f(_BAR_EXP)),
        (units.convert_density, "g/cm^3", "kg/m^3", _f(_G_EXP - _CM3_EXP)),
        (units.convert_velocity, "km/s", "m/s", _f(_KM_EXP)),
    ]
    for fn, src, dst, factor in cases:
        rev = float(jax.grad(lambda t, fn=fn, src=src, dst=dst: fn(t, src, dst))(x))
        _, fwd = jax.jvp(lambda t, fn=fn, src=src, dst=dst: fn(t, src, dst), (x,), (jnp.asarray(1.0),))
        assert_roundoff(rev - factor, scale=factor, n_ops=2, dtype=x.dtype, label=f"d {src}->{dst} reverse")
        assert_roundoff(float(fwd) - factor, scale=factor, n_ops=2, dtype=x.dtype, label=f"d {src}->{dst} forward")
        jit_out = jax.jit(fn, static_argnames=("src", "dst"))(x, src=src, dst=dst)
        assert float(jit_out) == float(fn(x, src, dst))


def test_region_three_is_delimited_and_defines_only_if8_names():
    """Units.py region 3 sits after the Phase 04 region, between named BEGIN and END comments, with only IF-8 names."""
    text = (ROOT / "src" / "eqhazard" / "core" / "units.py").read_text(encoding="utf-8")
    lines = text.splitlines()
    begin = next(i for i, ln in enumerate(lines) if ln.startswith("# BEGIN phase 08 region (IF-8)"))
    end = next(i for i, ln in enumerate(lines) if ln.startswith("# END phase 08 region (IF-8)"))
    end04 = next(i for i, ln in enumerate(lines) if ln.startswith("# END phase 04 region (IF-04b)"))
    assert end04 < begin < end
    defined = {
        t.id
        for node in ast.parse(text).body
        if begin < getattr(node, "lineno", 0) <= end and isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name) and not t.id.startswith("_")
    } | {
        node.name
        for node in ast.parse(text).body
        if begin < getattr(node, "lineno", 0) <= end
        and isinstance(node, ast.FunctionDef)
        and not node.name.startswith("_")
    }
    assert defined == {
        "STRESS_UNITS",
        "DENSITY_UNITS",
        "VELOCITY_CONVERSION_UNITS",
        "convert_stress",
        "convert_density",
        "convert_velocity",
    }


# ---- IF-8 literal-factor scan: the 1e5 and 1e-5 spellings live only in units.py (P01-C07 rule (b): 1e3, 1e-3) ----
_STRESS_FACTORS = (Decimal(10) ** _BAR_EXP, Decimal(10) ** -_BAR_EXP)


def _factor_operand(node: ast.AST) -> bool:
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or not isinstance(node.value, int | float):
        return False
    return abs(Decimal(repr(node.value))) in _STRESS_FACTORS


def scan_stress_factors(sources: dict[str, str]) -> list[str]:
    """Flag 10^5 and 10^-5 as operands of ``*`` and ``/`` in ``src/eqhazard`` outside ``core/units.py``."""
    found: list[str] = []
    for path, text in sources.items():
        if not path.startswith("src/eqhazard/") or path == "src/eqhazard/core/units.py":
            continue
        for node in ast.walk(ast.parse(text)):
            operands: list[ast.AST] = []
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.Div):
                operands = [node.left, node.right]
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Mult | ast.Div):
                operands = [node.value]
            if any(_factor_operand(o) for o in operands):
                found.append(f"{path}:{getattr(node, 'lineno', 0)}")
    return found


def test_stress_factor_scan_flags_planted_violations_and_the_repository_is_clean():
    """The scan flags 3 planted spellings (outside units.py only) and finds none in the real source tree."""
    planted = "a = x * 1e5\nb = x / 100000\nc *= 1e-05\nd = x * 1e4\n"
    found = scan_stress_factors({"src/eqhazard/planted.py": planted})
    assert sorted(found) == [f"src/eqhazard/planted.py:{i}" for i in (1, 2, 3)]
    assert scan_stress_factors({"src/eqhazard/core/units.py": planted}) == []
    assert scan_stress_factors({"tests/planted.py": planted}) == []
    files = sorted((ROOT / "src" / "eqhazard").rglob("*.py"))
    sources = {f.relative_to(ROOT).as_posix(): f.read_text(encoding="utf-8") for f in files}
    print(f"IF-8 factor scan: {len(sources)} files")
    assert len(sources) > 50
    assert scan_stress_factors(sources) == []
