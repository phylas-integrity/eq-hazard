"""Generate the README and gallery figures from real eqhazard output (CPU, deterministic, seconds).

Run: ``uv run --extra plot python scripts/figures/make_readme.py`` (or ``uv run --with matplotlib python ...``).

Figures (written to ``docs/_static/img/``):
    fig_fixture_motions.png    six analytic fixture motions with their exactly known values
    fig_provenance_combine.png ``eqhazard.motion.provenance.combine`` over all tag pairs

Every motion here is a SYNTHETIC_STOCHASTIC analytic fixture from ``eqhazard.testing.motions``.
None of it is measured data or an earthquake record.
"""

from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from eqhazard.motion.provenance import Provenance, combine, rank  # noqa: E402
from eqhazard.testing import motions as m  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs" / "_static" / "img"
BLUE, GREY, RED = "#2a6fb0", "#6b7280", "#c2410c"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 100,
            "savefig.dpi": 110,
            "svg.fonttype": "none",
        }
    )


def fig_fixture_motions() -> None:
    dt = 0.01
    cases = [
        ("harmonic", m.harmonic, {"amplitude": 2.0, "frequency": 2.0, "dt": dt, "n": 500}),
        ("damped_harmonic", m.damped_harmonic, {"amplitude": 2.0, "frequency": 2.0, "zeta": 0.05, "dt": dt, "n": 500}),
        ("linear_chirp", m.linear_chirp, {"amplitude": 2.0, "f0": 1.0, "f1": 8.0, "dt": dt, "n": 500}),
        (
            "sine_burst",
            m.sine_burst,
            {"amplitude": 2.0, "frequency": 2.0, "cycles": 3, "dt": dt, "n": 500, "start": 100},
        ),
        ("boxcar", m.boxcar, {"amplitude": 2.0, "dt": dt, "n": 500, "start": 150, "length": 100}),
        ("impulse", m.impulse, {"amplitude": 2.0, "dt": dt, "n": 500, "index": 200}),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True, sharey=True)
    for ax, (name, fn, params) in zip(axes.flat, cases, strict=True):
        motion = fn(**params)
        assert motion.provenance is Provenance.SYNTHETIC_STOCHASTIC
        acc = np.asarray(motion.acc)[0]
        t = np.arange(acc.size) * dt
        exact = m.exact_ims(name, **params)
        energy_numeric = float(np.sum(acc**2) * dt)
        lines = []
        if "peak" in exact:
            assert abs(np.abs(acc).max() - exact["peak"]) < 1e-12
            lines.append(f"peak |a| = {exact['peak']:.3f} m/s$^2$ (exact)")
        if "peak_upper_bound" in exact:
            assert np.abs(acc).max() <= exact["peak_upper_bound"] + 1e-12
            lines.append(f"peak |a| <= {exact['peak_upper_bound']:.3f} m/s$^2$ (bound)")
        if "energy" in exact:
            assert abs(energy_numeric - exact["energy"]) < 1e-9 * max(1.0, exact["energy"])
            lines.append(rf"$\Sigma a^2 dt$ = {exact['energy']:.4f} m$^2$/s$^3$ (exact)")
        ax.plot(t, acc, color=BLUE, lw=1.0)
        if "peak" in exact:
            ax.axhline(exact["peak"], color=RED, lw=0.7, ls="--")
        ax.set_title(name, fontsize=10)
        ax.text(0.02, 0.04, "\n".join(lines), transform=ax.transAxes, fontsize=7.5, color=GREY, va="bottom")
        ax.set_ylim(-3.2, 3.2)
    for ax in axes[1]:
        ax.set_xlabel("t [s]")
    for ax in axes[:, 0]:
        ax.set_ylabel("a [m/s$^2$]")
    fig.suptitle(
        "eqhazard.testing.motions: analytic fixtures (SYNTHETIC_STOCHASTIC), dashed line = exact peak", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig_fixture_motions.png")
    plt.close(fig)


def fig_provenance_combine() -> None:
    tags = list(Provenance)
    n = len(tags)
    grid = np.zeros((n, n))
    labels = [[None] * n for _ in range(n)]
    for i, a in enumerate(tags):
        for j, b in enumerate(tags):
            r = combine(a, b)
            assert r is combine(b, a)
            assert rank(r) == max(rank(a), rank(b))
            grid[i, j] = rank(r)
            labels[i][j] = r.value
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    ax.imshow(grid, cmap="Blues", vmin=-1.5, vmax=4.5)
    names = [t.value.replace("_", "\n", 1) for t in tags]
    ax.set_xticks(range(n), names, fontsize=7.5)
    ax.set_yticks(range(n), names, fontsize=7.5)
    ax.xaxis.tick_top()
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                labels[i][j].replace("_", "\n", 1),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if grid[i, j] >= 3 else "black",
            )
    ax.set_title("combine(row, column): the more synthetic tag always wins (all 25 pairs)", fontsize=10, pad=44)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_provenance_combine.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _style()
    fig_fixture_motions()
    fig_provenance_combine()
    for p in sorted(OUT.glob("fig_*.png")):
        print(p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
