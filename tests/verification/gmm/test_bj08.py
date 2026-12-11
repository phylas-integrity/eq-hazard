"""Verification of the Baker and Jayaram (2008) correlation model (criterion P03-C06, contract phase-03 5.6, S14).

Laws (Baker and Jayaram 2008, Earthquake Spectra 24(1), printed pp. 302 to 305), with ``Tmin = min(T1, T2)`` and
``Tmax = max(T1, T2)``::

    C1 = 1 - cos(pi/2 - 0.366 ln(Tmax / max(Tmin, 0.109)))
    C2 = 1 - 0.105 (1 - 1/(1 + e^(100 Tmax - 5))) (Tmax - Tmin)/(Tmax - 0.0099)   if Tmax < 0.2, else 0
    C3 = C2 if Tmax < 0.109, else C1
    C4 = C1 + 0.5 (sqrt(C3) - C3) (1 + cos(pi Tmin / 0.109))                      (5)
    rho = C2 if Tmax < 0.109; C1 if Tmin > 0.109; min(C2, C4) if Tmax < 0.2; else C4   (6)

The numerals above are the printed equations and appear here only as documentation: no test types one. Every
number a test uses is read from ``reference("baker_jayaram2008")`` (through ``load_constants``) or derived from the
quoted text. Reference key: baker_jayaram2008 (``reference_marks`` blocks the module while it is not VERIFIED).
"""

import math
import re
import struct
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eqhazard.gmm.base import load_constants
from eqhazard.gmm.correlation.bj08 import CONSTANTS, ENTRIES, REFERENCE_KEYS, BakerJayaram2008
from eqhazard.testing import provenance
from eqhazard.testing.invariants import CATALOG
from eqhazard.testing.refmarks import reference_marks
from eqhazard.testing.tolerances import ToleranceError, assert_roundoff, assert_taylor_slopes, roundoff_atol

pytestmark = [pytest.mark.verification, *reference_marks("baker_jayaram2008")]

KEY = "baker_jayaram2008"
NUMBER = re.compile(r"\d+\.\d+|\d+")
FRACTION = re.compile(r"(\d+)/(\d+)")
WORD_VALUES = {"square": Decimal(2)}


def _bits(x: float) -> bytes:
    return struct.pack(">d", x)


def _header_notes() -> dict[str, str]:
    """Return ``{column: note text}`` from the ``# note_<column>:`` lines of the stored data file."""
    node = provenance._load()[KEY]  # pyright: ignore[reportPrivateUsage]  # why: the registry dict holds the data path
    path = provenance.PKG / "references" / node["data"]
    notes: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"# note_(\w+):\s*(.*)$", line)
        if match:
            notes[match.group(1)] = match.group(2)
    return notes


def _printed_candidates(note: str) -> set[float]:
    """Return the values a transcriber's note says the printed equation carries (numerals, 1/2, the symbol pi)."""
    if re.search(r"symbol pi", note):
        return {math.pi}
    body = re.sub(r"^[^(]*\([^)]*\):\s*", "", note)  # drop "C1 (unnumbered, p303): ", whose numerals are labels
    out = {float(Decimal(token)) for token in NUMBER.findall(FRACTION.sub("", body))}
    out |= {float(Decimal(a) / Decimal(b)) for a, b in FRACTION.findall(body)}
    out |= {float(v) for word, v in WORD_VALUES.items() if word in body}
    return out


def _stored_signed(note: str) -> bool:
    """Return True when the note says the negative coefficient is stored signed or prints the minus sign."""
    return "signed" in note or re.search(r"'-\s*\d", note) is not None


def test_bj08_constants_match_quote():
    """Every constant of ``baker_jayaram2008`` equals the number printed in the quote or the transcriber's note.

    Equation (6) cutoffs are checked against the numerals of the registry ``quote`` in reading order (0.109, 0.109,
    0.2); every other constant against the numerals, fraction or symbol in its ``# note_`` line (the printed
    equation text of the stored file). Comparison is bitwise through ``decimal.Decimal`` (no tolerance). A sign is
    allowed only where the note says the coefficient is stored signed (D9).
    """
    constants = load_constants(KEY, CONSTANTS)
    assert REFERENCE_KEYS == (KEY,)
    quote = provenance.reference(KEY).quote
    printed = [float(Decimal(t)) for t in re.findall(r"\d+\.\d+", quote)]
    assert len(printed) == 3, f"expected the three eq. 6 cutoffs in the quote, found {printed}"
    for name, want in zip(("eq6_tmax_cutoff_c2", "eq6_tmin_cutoff_c1", "eq6_tmax_cutoff_min"), printed, strict=True):
        assert _bits(constants[name]) == _bits(want), f"{name}: {constants[name]!r} != quote numeral {want!r}"

    notes = _header_notes()
    # the period limits are one printed sentence ("between 0.01 and 10 seconds"), recorded in the min note
    limits = [float(Decimal(t)) for t in NUMBER.findall(notes["valid_period_min"].split("between", 1)[1])]
    for name, want in zip(("valid_period_min", "valid_period_max"), (limits[0], limits[1]), strict=True):
        assert _bits(constants[name]) == _bits(want), f"{name}: {constants[name]!r} != printed {want!r}"
        notes[name] = f"printed limit {want}"
    assert set(notes) == set(CONSTANTS), (
        f"notes without columns or columns without notes: {set(notes) ^ set(CONSTANTS)}"
    )
    failures: list[str] = []
    for name in CONSTANTS:
        value = constants[name]
        candidates = _printed_candidates(notes[name])
        magnitudes = {abs(c) for c in candidates}
        if abs(value) not in magnitudes or (value < 0 and not _stored_signed(notes[name])):
            failures.append(f"{name}={value!r} not printed in note {notes[name]!r} (candidates {sorted(candidates)})")
        elif not any(_bits(abs(value)) == _bits(m) for m in magnitudes):
            failures.append(f"{name}={value!r} differs bitwise from the printed numeral")
    assert not failures, "\n".join(failures)


N_GRID = 100  # log-spaced periods of the gate grid (contract 5.6, test design choice)


def _grid() -> np.ndarray:
    """Return ``N_GRID`` log-spaced periods over the validity range printed on p. 305 (read from the leaf)."""
    c = load_constants(KEY, CONSTANTS)
    return np.geomspace(c["valid_period_min"], c["valid_period_max"], N_GRID)


def test_bj08_matrix_symmetric_exactly():
    """Eq. 6 depends on ``(T1, T2)`` only through ``Tmin`` and ``Tmax``, so ``R == R.T`` bitwise (P03-C06).

    A model that evaluated ``C1`` with ``T1`` and ``T2`` in a fixed order (no min and max) is not symmetric and
    fails ``np.array_equal``. The pointwise form ``rho(a, b) == rho(b, a)`` is checked on the same grid.
    """
    periods = jnp.asarray(_grid())
    model = BakerJayaram2008.from_registry()
    r = np.asarray(model.matrix(periods))
    assert r.shape == (N_GRID, N_GRID)
    assert np.array_equal(r, r.T)
    a, b = np.meshgrid(_grid(), _grid()[::-1])
    assert np.array_equal(
        np.asarray(model.rho(jnp.asarray(a), jnp.asarray(b))), np.asarray(model.rho(jnp.asarray(b), jnp.asarray(a)))
    )


def test_bj08_unit_diagonal():
    """``rho(T, T) = 1`` to round-off: ``C2`` gives 1 and ``C1`` gives ``1 - cos(pi/2)`` (P03-C06, eq. 6).

    Budget: ``n_ops = 32`` covers the log, ratio, cosine and sum of one evaluation with margin; the measured defect
    is of the order of one ulp. A model that returns ``0.99 rho`` (a plausible mis-scaling) misses 1 by 1e-2 and
    must fail the same assertion, which is checked here on the mutant.
    """
    model = BakerJayaram2008.from_registry()
    r = np.asarray(model.matrix(jnp.asarray(_grid())))
    defect = float(np.max(np.abs(np.diag(r) - 1.0)))
    assert_roundoff(defect, scale=1.0, n_ops=32, dtype=r.dtype, label="bj08 unit diagonal")
    mutant = 0.99 * r
    mutant_defect = float(np.max(np.abs(np.diag(mutant) - 1.0)))
    with pytest.raises(ToleranceError):
        assert_roundoff(mutant_defect, scale=1.0, n_ops=32, dtype=r.dtype, label="bj08 unit diagonal (0.99 rho mutant)")


def test_bj08_psd_100_period_grid():
    """The 100-period matrix passes ``CATALOG["covariance_psd"]`` with no regularization (P03-C06, R11).

    The paper states that positive definiteness of eq. 6 "has been verified" (p. 307). The check here is the
    catalog's: exact symmetry to ``n_ops = 4`` and no eigenvalue below ``-roundoff_atol(10 n)``. The minimum
    eigenvalue is logged by the checker. A symmetric indefinite matrix, built by negating the largest off-diagonal
    pair of ``R``, must fail the same checker (otherwise the check is vacuous).
    """
    entry = ENTRIES[0]
    r = BakerJayaram2008.from_registry().matrix(jnp.asarray(_grid()))
    out = CATALOG["covariance_psd"](entry, r)
    assert out["asymmetry"] == 0.0
    assert out["min_eigenvalue"] > 0.0, f"matrix not positive definite on the gate grid: {out['min_eigenvalue']:.3e}"

    off = np.abs(np.asarray(r) - np.diag(np.diag(np.asarray(r))))
    i, j = np.unravel_index(np.argmax(off), off.shape)
    mutant = np.asarray(r).copy()
    mutant[i, j] = mutant[j, i] = -mutant[i, j]
    assert np.array_equal(mutant, mutant.T)
    lam_mutant = float(np.linalg.eigvalsh(mutant)[0])
    assert lam_mutant < 0.0
    with pytest.raises(ToleranceError):
        CATALOG["covariance_psd"](entry, jnp.asarray(mutant))


def _printed(t1: float, t2: float, k: dict[str, float]) -> dict[str, float | str]:
    """Return the pieces ``C1`` to ``C4``, the rung of eq. 6 taken and ``rho`` from the printed text.

    Independent scalar code: ``math``, an if / else-if ladder as printed, no shared helper with the library.
    ``case`` is ``"C2"``, ``"C1"``, ``"min"`` or ``"C4"``.
    """
    tmin, tmax = min(t1, t2), max(t1, t2)
    angle = k["c1_pi_numerator"] / k["c1_pi_divisor"] + k["c1_ln_coef"] * math.log(tmax / max(tmin, k["c1_tmin_floor"]))
    c1 = k["c1_one_lead"] - math.cos(angle)
    if tmax < k["c2_tmax_cutoff"]:
        e = math.exp(k["c2_logistic_rate"] * tmax + k["c2_logistic_offset"])
        s = k["c2_inner_one"] - k["c2_logistic_one"] / (k["c2_logistic_one"] + e)
        c2 = k["c2_one_lead"] + k["c2_coef"] * s * (tmax - tmin) / (tmax + k["c2_denom_offset"])
    else:
        c2 = k["c2_otherwise_value"]
    c3 = c2 if tmax < k["c3_tmax_cutoff"] else c1
    c4 = c1 + k["c4_half"] * (math.sqrt(c3) - c3) * (k["c4_one"] + math.cos(k["c4_pi"] * tmin / k["c4_period_divisor"]))
    if tmax < k["eq6_tmax_cutoff_c2"]:
        case, rho = "C2", c2
    elif tmin > k["eq6_tmin_cutoff_c1"]:
        case, rho = "C1", c1
    elif tmax < k["eq6_tmax_cutoff_min"]:
        case, rho = "min", min(c2, c4)
    else:
        case, rho = "C4", c4
    return {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "case": case, "rho": rho}


def test_bj08_range_and_cases():
    """``rho`` lies in [-1, 1], every rung of eq. 6 is hit, and the model equals the printed ladder to round-off.

    The reference is ``_printed`` (scalar ``math``, written from the quoted equations, not from the library). The
    ``min(C2, C4)`` rung must take ``C2`` for some pairs and ``C4`` for others on the grid, so a model that always
    took one of them fails. Values at the eq. 6 breakpoints (one ulp below, at and one ulp above each) are logged:
    that is where a transcription error in an inequality shows.
    """
    k = load_constants(KEY, CONSTANTS)
    grid = _grid()
    r = np.asarray(BakerJayaram2008.from_registry().matrix(jnp.asarray(grid)))
    ref = np.empty_like(r)
    cases = {"C2": 0, "C1": 0, "min": 0, "C4": 0, "min_takes_c2": 0, "min_takes_c4": 0}
    for i, a in enumerate(grid):
        for j, b in enumerate(grid):
            piece = _printed(float(a), float(b), k)
            ref[i, j] = float(piece["rho"])
            cases[str(piece["case"])] += 1
            if piece["case"] == "min":
                cases["min_takes_c2" if float(piece["c2"]) <= float(piece["c4"]) else "min_takes_c4"] += 1
    assert all(n > 0 for n in cases.values()), f"a rung or arm of eq. 6 is never hit on the grid: {cases}"
    assert r.min() >= -1.0, f"rho below -1: {r.min()}"
    assert r.max() <= 1.0, f"rho above 1: {r.max()}"
    assert_roundoff(float(np.max(np.abs(r - ref))), scale=1.0, n_ops=64, dtype=r.dtype, label="bj08 vs printed ladder")

    model = BakerJayaram2008.from_registry()
    for name, partner in (
        ("eq6_tmax_cutoff_c2", grid[0]),
        ("eq6_tmin_cutoff_c1", grid[-1]),
        ("eq6_tmax_cutoff_min", grid[0]),
    ):
        edge = k[name]
        xs = (float(np.nextafter(edge, 0.0)), edge, float(np.nextafter(edge, np.inf)))
        values = [float(model.rho(jnp.asarray(x), jnp.asarray(float(partner)))) for x in xs]
        print(f"bj08 boundary {name} = {edge}: rho(below, at, above) with partner {partner:.4g} s = {values}")
    print(f"bj08 rung counts on the {N_GRID} x {N_GRID} grid: {cases}")


def _switch_root(tmin: float, k: dict[str, float]) -> float | None:
    """Return Tmax where ``C2 = C4`` inside the third rung at fixed ``Tmin`` (bisection, 60 halvings), else None."""
    lo, hi = k["eq6_tmax_cutoff_c2"], float(np.nextafter(k["eq6_tmax_cutoff_min"], 0.0))

    def g(tmax: float) -> float:
        piece = _printed(tmin, tmax, k)
        return float(piece["c2"]) - float(piece["c4"])

    if g(lo) * g(hi) >= 0.0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(lo) * g(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_bj08_switch_curve_and_sqrt_kink_located():
    """The ``min(C2, C4)`` switch curve and the ``sqrt(C3)`` kink are where S14 (iii) and (iv) say, and ``kinks`` knows.

    (iii) Inside the third rung ``C2 - C4`` changes sign at one ``Tmax`` per ``Tmin``; the test bisects it on its own
    printed transcription (60 halvings, test design choice) and requires the model's signed distance
    ``Tmax - root`` to agree to round-off, and ``C2 - C4`` to change sign across the root. (iv) ``C1 = 0`` where the
    cosine argument ``pi/2 - 0.366 ln(Tmax / 0.109)`` (constants from the leaf) reaches zero, so
    ``Tmax = 0.109 exp(-(pi/2)/(-0.366))``; the test derives it from the constants, checks ``C1`` vanishes there and
    that the one-sided slopes of ``rho`` at ``Tmin`` below the first breakpoint have opposite signs. The distances
    to the plain case boundaries are exact differences. Located values and slopes are logged.
    """
    k = load_constants(KEY, CONSTANTS)
    model = BakerJayaram2008.from_registry()
    floor = k["c1_tmin_floor"]
    tmins = (k["valid_period_min"], math.sqrt(k["valid_period_min"] * floor), 0.9 * floor)
    for tmin in tmins:
        root = _switch_root(tmin, k)
        assert root is not None, f"no C2 = C4 crossing in the third rung at Tmin = {tmin}"
        left = _printed(tmin, float(np.nextafter(root, 0.0)), k)
        right = _printed(tmin, float(np.nextafter(root, np.inf)), k)
        assert (float(left["c2"]) - float(left["c4"])) * (float(right["c2"]) - float(right["c4"])) <= 0.0
        tmax = 0.5 * (k["eq6_tmax_cutoff_c2"] + k["eq6_tmax_cutoff_min"])
        got = model.kinks(jnp.asarray(tmin), jnp.asarray(tmax))
        assert_roundoff(
            abs(float(got["switch_curve"]) - (tmax - root)),
            scale=k["eq6_tmax_cutoff_min"],
            n_ops=256,
            dtype=np.float64,
            label="bj08 switch curve distance",
        )
        print(f"bj08 switch curve: Tmin = {tmin:.4g} s, C2 = C4 at Tmax = {root:.6f} s")

    tk = floor * math.exp(-(k["c1_pi_numerator"] / k["c1_pi_divisor"]) / k["c1_ln_coef"])
    at = _printed(tmins[0], tk, k)
    assert abs(float(at["c1"])) <= roundoff_atol(32, 1.0, np.float64)
    delta = 1e-3
    slopes = []
    for side in (-1.0, 1.0):
        x0, x1 = tk * (1.0 + side * 2.0 * delta), tk * (1.0 + side * delta)
        slopes.append((float(_printed(tmins[0], x1, k)["rho"]) - float(_printed(tmins[0], x0, k)["rho"])) / (x1 - x0))
    assert slopes[0] * slopes[1] < 0.0, f"no sign change of d rho / d Tmax across the sqrt kink: {slopes}"
    got = model.kinks(jnp.asarray(tmins[0]), jnp.asarray(tk * 1.25))
    assert_roundoff(
        abs(float(got["sqrt_kink"]) - 0.25 * tk), scale=tk, n_ops=16, dtype=np.float64, label="bj08 sqrt kink distance"
    )
    print(f"bj08 sqrt kink: C3 = C1 = 0 at Tmax = {tk:.4f} s, slopes {slopes[0]:.4e} and {slopes[1]:.4e}")

    t1, t2 = tmins[1], 0.5 * (k["eq6_tmax_cutoff_c2"] + k["eq6_tmax_cutoff_min"])
    got = model.kinks(jnp.asarray(t1), jnp.asarray(t2))
    for name, edge, value in (
        ("tmax_eq6_c2", k["eq6_tmax_cutoff_c2"], t2),
        ("tmin_eq6_c1", k["eq6_tmin_cutoff_c1"], t1),
        ("tmax_eq6_min", k["eq6_tmax_cutoff_min"], t2),
        ("tmax_c2_cutoff", k["c2_tmax_cutoff"], t2),
        ("tmax_c3_cutoff", k["c3_tmax_cutoff"], t2),
        ("tmin_floor", floor, t1),
        ("tie", 0.0, t1 - t2),
    ):
        assert float(got[name]) == value - edge, f"{name}: {float(got[name])!r} != {value - edge!r}"


def test_bj08_gradients_finite_everywhere():
    """``d rho / d T`` is finite on both periods in every rung, including where naive branches give NaN (S14 (iv), (v)).

    Points: ``Tmax`` between the ``C2`` exponential overflow point and the sqrt kink, just either side of the kink,
    beyond it up to the upper validity limit, the ``Tmin`` hinge and ``T1 = T2``; ``jvp`` and ``vjp`` (via ``grad``)
    both. Away from every declared kink (the model's own ``kinks``) the Taylor remainders of ``rho`` in ``Tmax``
    show slopes 1 and 2 (``assert_taylor_slopes``), so the finite gradient is also the right one.
    """
    k = load_constants(KEY, CONSTANTS)
    model = BakerJayaram2008.from_registry()
    lo, hi = k["valid_period_min"], k["valid_period_max"]
    tmin = 0.5 * (lo + k["c1_tmin_floor"])
    tk = k["c1_tmin_floor"] * math.exp(-(k["c1_pi_numerator"] / k["c1_pi_divisor"]) / k["c1_ln_coef"])
    tmaxs = [
        0.5 * (tk + hi),
        0.5 * (hi + tk) + 0.25 * (hi - tk),
        0.999 * tk,
        1.001 * tk,
        hi,
        0.5 * (tk + k["c1_tmin_floor"]),
    ]
    tmaxs += [tmin, k["c1_tmin_floor"], k["eq6_tmax_cutoff_min"], lo]
    for tmax in tmaxs:
        for argnum in (0, 1):
            g = jax.grad(model.rho, argnums=argnum)(jnp.asarray(tmin), jnp.asarray(tmax))
            assert bool(jnp.isfinite(g)), f"d rho / d t{argnum + 1} not finite at Tmin={tmin}, Tmax={tmax}: {g}"
        _, tangent = jax.jvp(model.rho, (jnp.asarray(tmin), jnp.asarray(tmax)), (jnp.asarray(1.0), jnp.asarray(1.0)))
        assert bool(jnp.isfinite(tangent)), f"jvp not finite at Tmin={tmin}, Tmax={tmax}"

    for tmax in (0.5 * (tk + hi), 0.5 * (hi + tk) + 0.25 * (hi - tk)):
        dist = model.kinks(jnp.asarray(tmin), jnp.asarray(tmax))
        h0 = 0.25 * min(abs(float(v)) for v in dist.values() if np.isfinite(float(v)))
        hs = h0 / 2.0 ** np.arange(5)
        g = float(jax.grad(model.rho, argnums=1)(jnp.asarray(tmin), jnp.asarray(tmax)))
        base = float(model.rho(jnp.asarray(tmin), jnp.asarray(tmax)))
        r0 = [abs(float(model.rho(jnp.asarray(tmin), jnp.asarray(tmax + h))) - base) for h in hs]
        r1 = [abs(float(model.rho(jnp.asarray(tmin), jnp.asarray(tmax + h))) - base - h * g) for h in hs]
        assert_taylor_slopes(
            hs, r0, r1, scale=max(abs(base), 1.0), label=f"bj08 d rho/d Tmax at {tmax:.4g}", dtype=np.float64
        )
