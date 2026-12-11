"""Unit conversions (eqhazard.core.units) and the P01-C07 rules that keep conversions in one module.

Reference key: ``standard_gravity`` (VERIFIED, method tabulated; the printed value is read back from the registry
quote, never typed here). Equations: contract phase-01 E17 (g, SI prefixes, ms to s).
"""

import ast
import pathlib
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.core import units
from eqhazard.testing import provenance as prov
from eqhazard.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[3]
UNVERIFIED_REGISTRY = {
    "standard_gravity": {
        "status": "UNVERIFIED",
        "source": "stub",
        "locator": "stub",
        "quote": "",
        "value": float("nan"),
    }
}


def test_standard_gravity_raises_while_unverified(monkeypatch):
    """standard_gravity() reads reference('standard_gravity'); an UNVERIFIED entry (stubbed _load) raises."""
    monkeypatch.setattr(prov, "_load", lambda: UNVERIFIED_REGISTRY)
    with pytest.raises(prov.UnverifiedReference, match="standard_gravity"):
        units.standard_gravity()


def test_g_conversion_raises_while_unverified(monkeypatch):
    """Any conversion involving g raises UnverifiedReference (no typed constant exists in the code)."""
    monkeypatch.setattr(prov, "_load", lambda: UNVERIFIED_REGISTRY)
    with pytest.raises(prov.UnverifiedReference):
        units.convert_acceleration(jnp.ones(3), "g", "m/s^2")
    with pytest.raises(prov.UnverifiedReference):
        units.convert_acceleration(jnp.ones(3), "g", "g")


def test_internal_unit_convention():
    """The internal convention is m/s^2 and g is among the accepted external units."""
    assert units.ACC_UNITS == "m/s^2"
    assert "g" in units.ACCELERATION_UNITS


def test_cm_per_s2_roundtrip_is_exact_si_prefix():
    """cm/s^2 -> m/s^2 divides by 100 (SI prefix) and round-trips to round-off."""
    a = jnp.asarray([1.0, -250.0, 3.5])
    m = units.convert_acceleration(a, "cm/s^2", "m/s^2")
    assert_array_roundoff(m, a / 100.0, n_ops=2, dtype=a.dtype, label="cm->m")
    back = units.convert_acceleration(m, "m/s^2", "cm/s^2")
    assert_array_roundoff(back, a, n_ops=4, dtype=a.dtype, label="roundtrip")


def test_identity_and_unknown_units():
    """Same-unit conversion returns the input; unknown names raise ValueError."""
    a = jnp.ones(2)
    assert units.convert_acceleration(a, "m/s^2", "m/s^2") is a
    with pytest.raises(ValueError, match="unknown acceleration unit"):
        units.convert_acceleration(a, "ft/s^2", "m/s^2")
    with pytest.raises(ValueError, match="unknown acceleration unit"):
        units.convert_acceleration(a, "ft/s^2", "ft/s^2")


def test_g_conversion_with_stubbed_registry(monkeypatch):
    """With a stubbed registry (value 2.0 is a stand-in, not physical) g converts by multiplication."""
    stub = prov.Reference("standard_gravity", 2.0, 0.0, "published", "m/s^2", "stub", "stub", "stub")
    monkeypatch.setattr(prov, "reference", lambda key: stub)
    a = jnp.asarray([1.0, 2.0])
    to_ms2 = units.convert_acceleration(a, "g", "m/s^2")
    assert_array_roundoff(to_ms2, 2.0 * a, n_ops=2, dtype=a.dtype, label="g->m/s2")
    assert_array_roundoff(units.convert_acceleration(to_ms2, "m/s^2", "g"), a, n_ops=2, dtype=a.dtype, label="back")
    assert units.standard_gravity() == 2.0


def test_length_conversion():
    """Km <-> m multiplies or divides by 1000; unknown units raise."""
    x = jnp.asarray([0.5, 12.0])
    assert_array_roundoff(units.convert_length(x, "km", "m"), 1000.0 * x, n_ops=2, dtype=x.dtype, label="km->m")
    assert_array_roundoff(units.convert_length(1000.0 * x, "m", "km"), x, n_ops=2, dtype=x.dtype, label="m->km")
    assert units.convert_length(x, "km", "km") is x
    with pytest.raises(ValueError, match="unknown length unit"):
        units.convert_length(x, "mi", "km")


# ---------------------------------------------------------------------------------------------------------
# P01-C07: standard gravity, g and time conversions
# ---------------------------------------------------------------------------------------------------------
_PRINTED = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*cm/s2")


def _printed_decimal() -> Decimal:
    """Return the number printed before ``cm/s2`` in the registry quote of standard_gravity."""
    match = _PRINTED.search(prov.reference("standard_gravity").quote)
    assert match is not None, "registry quote of standard_gravity prints no 'cm/s2' value"
    return Decimal(match.group(1))


def test_standard_gravity_matches_printed_quote():
    """Registry standard_gravity (BIPM SI Brochure, 3rd CGPM) is the exact SI form of the printed cm/s2 value."""
    ref = prov.reference("standard_gravity")
    expected = _printed_decimal() * Decimal("0.01")  # exact decimal arithmetic (1 cm = 1e-2 m)
    assert float(expected) == ref.value
    assert float(units.convert_acceleration(jnp.asarray(1.0), "g", "m/s^2")) == ref.value
    assert units.standard_gravity() == ref.value
    assert ref.band == 0.0
    assert ref.band_kind == "defined"
    assert ref.units == "m/s^2"


def test_g_conversion_roundtrip():
    """Round trip g -> m/s^2 -> g is the identity to round-off (two multiplications, one division)."""
    a = jnp.asarray(np.random.default_rng(7).normal(scale=3.0, size=500))
    back = units.convert_acceleration(units.convert_acceleration(a, "g", "m/s^2"), "m/s^2", "g")
    assert_array_roundoff(back, a, n_ops=4, dtype=a.dtype, label="g roundtrip n=500")


def test_ms_to_s_conversion():
    """Conversion ms -> s is one correctly rounded division, equal to float(Fraction(x) / 1000) (E17), 200,000 x."""
    rng = np.random.default_rng(20260101)
    mant = rng.integers(0, 10**9, size=200_000)
    decs = rng.integers(0, 7, size=200_000)
    mismatches = 0
    for m, d in zip(mant.tolist(), decs.tolist(), strict=True):
        x = float(f"{m}e-{d}")
        mismatches += units.convert_time(x, "ms", "s") != float(Fraction(x) / 1000)
    print(f"ms->s: {mismatches} mismatches of 200000")
    assert mismatches == 0
    assert units.convert_time(5.0, "s", "ms") == 5000.0
    x = 0.25
    assert units.convert_time(x, "s", "s") == x
    assert units.convert_time(x, "ms", "ms") == x
    assert "ms" in units.TIME_UNITS
    assert "s" in units.TIME_UNITS
    with pytest.raises(ValueError, match="unknown time unit"):
        units.convert_time(1.0, "min", "s")
    with pytest.raises(ValueError, match="unknown time unit"):
        units.convert_time(1.0, "s", "hr")


def test_dimensionless_conversion():
    """Percent <-> fraction (IR-1) is one correctly rounded division or multiplication by 100 (SI-free, exact).

    ``convert_dimensionless(x, "%", "1")`` equals ``float(Fraction(x) / 100)`` (exact rational, rounded once) for level
    strings ``s``, the way the duration levels "D5-95" are read; the reverse
    direction round-trips; unknown names raise. No reference key.
    """
    mismatches = 0
    cases = ["5", "75", "95", "12.5", "0.1", "33.3", "99.99", "100", "0"]
    for s in cases:
        expected = float(Fraction(float(s)) / 100)  # exact rational quotient, rounded once
        mismatches += units.convert_dimensionless(float(s), "%", "1") != expected
    print(f"percent -> fraction: {mismatches} mismatches of {len(cases)}")
    assert mismatches == 0
    x = jnp.asarray([5.0, 75.0, 95.0, 0.5])
    frac = units.convert_dimensionless(x, "%", "1")
    assert_array_roundoff(frac, x / 100.0, n_ops=2, dtype=x.dtype, label="percent->fraction")
    assert_array_roundoff(
        units.convert_dimensionless(frac, "1", "%"), x, n_ops=4, dtype=x.dtype, label="percent roundtrip"
    )
    assert units.convert_dimensionless(x, "%", "%") is x
    assert units.convert_dimensionless(x, "1", "1") is x
    assert units.VELOCITY_UNITS == ("m/s",)
    assert units.DIMENSIONLESS_UNITS == ("1", "%")
    with pytest.raises(ValueError, match="unknown dimensionless unit"):
        units.convert_dimensionless(1.0, "ppm", "1")
    with pytest.raises(ValueError, match="unknown dimensionless unit"):
        units.convert_dimensionless(1.0, "%", "ppm")


# ---- AST scans (rules (a) to (d)); every scanner takes {repo-relative posix path: source} -----------------
UNITS_PATH = "src/eqhazard/core/units.py"
SELF_PATH = "tests/unit/core/test_units.py"
_UNIT_LIKE = re.compile(r"^(g|gal|mg|(c|m)?m/s(ec)?(\^?2|/s(ec)?|2)?|(m)?s|km)$", re.IGNORECASE)
_CONVERSION_NAME = re.compile(r"(to|from|per)_?(g|gal|cm|cms2|ms2|ms|msec)\b", re.IGNORECASE)
_FACTOR_VALUES = (Decimal(100), Decimal("0.01"), Decimal(1000), Decimal("0.001"))
_ARITH_FUNCS = {"multiply", "divide"}
_UNIT_CALLS = {  # name -> positional indices holding a unit name
    "convert_acceleration": (1, 2),
    "convert_length": (1, 2),
    "convert_time": (1, 2),
    "create": (),
    "raw_to_motion": (),
    "RawRecord": (2,),
}
_UNIT_KEYWORDS = {"units", "src", "dst"}


def _is_src(path: str) -> bool:
    return path.startswith("src/eqhazard/")


def _digits(value: Decimal) -> tuple[int, ...]:
    return value.normalize().as_tuple().digits


def _constant_decimal(node: ast.AST) -> Decimal | None:
    """Return a number or Decimal-parseable string constant as a Decimal, else None."""
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
        return None
    v = node.value
    try:
        if isinstance(v, int):
            d = Decimal(v)
        elif isinstance(v, float):
            d = Decimal(repr(v))
        elif isinstance(v, str):
            d = Decimal(v.strip())
        else:
            return None
    except InvalidOperation:
        return None
    return d if d.is_finite() else None


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _lineno(node: ast.AST) -> int:
    return int(getattr(node, "lineno", 0))


def _exempt_nodes(tree: ast.AST) -> set[int]:
    """Ids of every node inside a ``pytest.raises(...)`` call or ``with pytest.raises(...)`` body."""

    def is_raises(n: ast.AST) -> bool:
        return (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "raises"
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "pytest"
        )

    out: set[int] = set()
    for node in ast.walk(tree):
        if is_raises(node):
            out.update(id(c) for c in ast.walk(node))
        elif isinstance(node, ast.With) and any(is_raises(i.context_expr) for i in node.items):
            for stmt in node.body:
                out.update(id(c) for c in ast.walk(stmt))
    return out


def scan_gravity_digits(sources: dict[str, str], digits: tuple[int, ...]) -> list[str]:
    """Flag (a) constants whose normalized significant digits equal the printed gravity digits, any power of ten."""
    found: list[str] = []
    for path, text in sources.items():
        for node in ast.walk(ast.parse(text)):
            d = _constant_decimal(node)
            if d is not None and d != 0 and _digits(d) == digits:
                found.append(f"{path}:{_lineno(node)}")
    return found


def _factor_operand(node: ast.AST) -> bool:
    d = _constant_decimal(node)
    return d is not None and abs(d) in _FACTOR_VALUES


def scan_conversion_factors(sources: dict[str, str]) -> list[str]:
    """Flag (b) in src (not core/units.py): 100, 1e-2, 1000, 1e-3 as operands of * and /, numpy ops, Decimal."""
    found: list[str] = []
    for path, text in sources.items():
        if not _is_src(path) or path == UNITS_PATH:
            continue
        for node in ast.walk(ast.parse(text)):
            operands: list[ast.AST] = []
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.Div):
                operands = [node.left, node.right]
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Mult | ast.Div):
                operands = [node.value]
            elif isinstance(node, ast.Call):
                f = node.func
                module = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else ""
                name = _call_name(node)
                if (name in _ARITH_FUNCS and module in {"np", "jnp", "numpy"}) or name == "Decimal":
                    operands = list(node.args)
            if any(_factor_operand(o) for o in operands):
                found.append(f"{path}:{_lineno(node)}")
    return found


def scan_unit_names(sources: dict[str, str]) -> list[str]:
    """Flag (c) bare unit-like strings in src and constant unit arguments of converters, outside units.py and raises."""
    allowed = set(
        units.ACCELERATION_UNITS
        + units.VELOCITY_UNITS
        + units.LENGTH_UNITS
        + units.TIME_UNITS
        + units.DIMENSIONLESS_UNITS
    )
    found: list[str] = []
    for path, text in sources.items():
        if path in {UNITS_PATH, SELF_PATH}:
            continue
        tree = ast.parse(text)
        exempt = _exempt_nodes(tree)
        for node in ast.walk(tree):
            if id(node) in exempt:
                continue
            if (
                _is_src(path)
                and isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and _UNIT_LIKE.match(node.value)
                and node.value not in allowed
            ):
                found.append(f"{path}:{_lineno(node)}: bare {node.value!r}")
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if name not in _UNIT_CALLS:
                    continue
                if name == "create" and not (
                    isinstance(node.func, ast.Attribute) and "Motion" in ast.unparse(node.func.value)
                ):
                    continue
                args = [node.args[i] for i in _UNIT_CALLS[name] if i < len(node.args)]
                args += [k.value for k in node.keywords if k.arg in _UNIT_KEYWORDS]
                found.extend(
                    f"{path}:{_lineno(node)}: call {name}({a.value!r})"
                    for a in args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value not in allowed
                )
    return found


def scan_conversion_functions(sources: dict[str, str]) -> list[str]:
    """Flag (d) function definitions named like a conversion, outside core/units.py."""
    found: list[str] = []
    for path, text in sources.items():
        if path == UNITS_PATH:
            continue
        found.extend(
            f"{path}:{node.lineno}: def {node.name}"
            for node in ast.walk(ast.parse(text))
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _CONVERSION_NAME.search(node.name)
        )
    return found


def _repo_sources() -> dict[str, str]:
    files = sorted((ROOT / "src" / "eqhazard").rglob("*.py")) + sorted((ROOT / "tests").rglob("*.py"))
    return {f.relative_to(ROOT).as_posix(): f.read_text(encoding="utf-8") for f in files}


def test_no_conversion_literals_outside_units_module():
    """Rules (a) to (d) of P01-C07 over src/eqhazard and tests: gravity by digits, factors, unit names, converters."""
    sources = _repo_sources()
    digits = _digits(_printed_decimal())
    findings = {
        "a gravity digits": scan_gravity_digits(sources, digits),
        "b conversion factors": scan_conversion_factors(sources),
        "c unit names": scan_unit_names(sources),
        "d conversion functions": scan_conversion_functions(sources),
    }
    counts = {k: len(v) for k, v in findings.items()}
    print(f"files scanned: {len(sources)}; findings: {counts}")
    assert len(sources) > 50
    assert not any(findings.values()), findings


def test_conversion_scan_catches_planted_violations():
    """Each scan flags its 3 planted violations (in-memory sources) and spares pytest.raises and test-side factors."""
    printed_digits = _digits(_printed_decimal())
    digits = "".join(str(d) for d in printed_digits)
    planted_a = (
        f"x = {digits[0]}.{digits[1:]}\n"  # line 1: the value in m/s^2
        f"y = {digits[:3]}.{digits[3:]}\n"  # line 2: scaled by 100 (cm/s^2)
        f"z = '0.0{digits}'\n"  # line 3: string, scaled by a power of ten
        "w = 9.81\n"  # line 4: other digits, not flagged
    )
    assert sorted(scan_gravity_digits({"tests/planted.py": planted_a}, printed_digits)) == [
        "tests/planted.py:1",
        "tests/planted.py:2",
        "tests/planted.py:3",
    ]
    planted_b = "x /= 1e2\nz = x / 100.0\nnp.multiply(a, 0.001)\nk = x * 2.5\n"
    found_b = scan_conversion_factors({"src/eqhazard/planted.py": planted_b})
    assert sorted(found_b) == [f"src/eqhazard/planted.py:{i}" for i in (1, 2, 3)]
    assert scan_conversion_factors({"tests/planted.py": "h = 0.01 / 2 ** 3\n"}) == []
    assert scan_conversion_factors({UNITS_PATH: "x = a / 100.0\n"}) == []
    planted_c = (
        "A = 'cm/sec2'\n"  # 1
        "B = 'cm/s'\n"  # 2 (a velocity unit outside the allowed set; 'm/s' is a member since IR-1)
        "convert_acceleration(a, 'gal', 'm/s^2')\n"  # 3
        "with pytest.raises(ValueError):\n"
        "    convert_acceleration(a, 'gal', 'm/s^2')\n"  # exempt
        "C = 'm/s^2'\n"  # member, fine
        "E = 'm/s'\n"  # member since IR-1 (VELOCITY_UNITS), fine
        "D = Motion.create(acc, 0.01, provenance=p, source='s', units='g')\n"  # member, fine
    )
    found_c = scan_unit_names({"src/eqhazard/planted.py": planted_c})
    assert sorted({f.split(":")[1] for f in found_c}) == ["1", "2", "3"], found_c
    planted_d = "def to_g(a):\n    pass\n\n\ndef cm_to_ms2(a):\n    pass\n\n\ndef per_msec(a):\n    pass\n"
    assert len(scan_conversion_functions({"tests/planted.py": planted_d})) == 3
    assert scan_conversion_functions({UNITS_PATH: planted_d}) == []


# =========================================================================================================
# Phase 03 region (contract phase-03 section 2.2): ln acceleration shift used by every GMM (S1)
# =========================================================================================================
def test_ln_acceleration_shift_is_ln_of_the_conversion_factor(monkeypatch):
    """ln_acceleration_shift(src, dst) = ln(convert_acceleration(1, src, dst)); g -> m/s^2 is ln g_n (S1, R3).

    Reference key: ``standard_gravity``. The expected ln g_n is built from the printed quote with exact decimal
    arithmetic (Decimal.ln at 28 digits), never typed; a sign error (m/s^2 -> g) fails the bound by 2 |ln g_n|.
    """
    ln_g = float((_printed_decimal() * Decimal("0.01")).ln())
    shift = units.ln_acceleration_shift("g", "m/s^2")
    assert_roundoff(shift - ln_g, scale=ln_g, n_ops=4, dtype=np.float64, label="ln_acceleration_shift g -> m/s^2")
    assert abs(2.0 * ln_g) > roundoff_atol(4, ln_g, np.float64), "a flipped sign would pass: the test is vacuous"
    back = units.ln_acceleration_shift("m/s^2", "g")
    assert_roundoff(shift + back, scale=ln_g, n_ops=4, dtype=np.float64, label="shift reversal")
    assert units.ln_acceleration_shift("m/s^2", "m/s^2") == 0.0
    cm_shift = units.ln_acceleration_shift("cm/s^2", "m/s^2")
    expected_cm = -float(Decimal(100).ln())
    assert_roundoff(cm_shift - expected_cm, scale=expected_cm, n_ops=4, dtype=np.float64, label="cm/s^2 -> m/s^2")
    chain = units.ln_acceleration_shift("g", "cm/s^2") + cm_shift
    assert_roundoff(chain - shift, scale=ln_g, n_ops=8, dtype=np.float64, label="g -> cm/s^2 -> m/s^2 chain")
    x = jnp.asarray([0.01, 0.5, 2.0])
    via_exp = jnp.exp(jnp.log(x) + shift)
    assert_array_roundoff(
        via_exp, units.convert_acceleration(x, "g", "m/s^2"), n_ops=8, dtype=x.dtype, label="exp(ln x + shift)"
    )
    with pytest.raises(ValueError, match="unknown acceleration unit"):
        units.ln_acceleration_shift("ft/s^2", "m/s^2")
    monkeypatch.setattr(prov, "_load", lambda: UNVERIFIED_REGISTRY)
    with pytest.raises(prov.UnverifiedReference, match="standard_gravity"):
        units.ln_acceleration_shift("g", "m/s^2")
