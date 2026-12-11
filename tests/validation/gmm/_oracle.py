"""Shared grid, scenario builders and model drivers of the pygmm and OpenQuake oracle tests (contract 4.1, 4.2).

Test data, not reference values: the rectangle sizes, Ztor, dips, explicit z values and Vs30 pairs below are test design
choices (contract 4.1 fixes M, Rrup, Vs30 and the IMs). Geometry is exact (``_geometry``).
"""

import dataclasses
import itertools
from typing import Any

import jax.numpy as jnp
import numpy as np
from _geometry import Plane, distances, site_at_rrup

from eqhazard import registry
from eqhazard.core.interfaces import IMSpec, RuptureContext, SiteContext

KEYS = ("ask14", "bssa14", "cb14", "cy14", "i14")
MAGNITUDES = (5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0)
RRUPS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
VS30S = (270.0, 760.0)
IM_PERIODS = (0.0, 0.2, 1.0, 3.0)  # 0 is PGA
ZTOR = 1.0
# geometry cases: name -> (dip, rake, mechanism string of pygmm, side of the site)
GEOMETRIES = {
    "ss_vertical": (90.0, 0.0, "SS", "footwall"),
    "reverse_footwall": (45.0, 90.0, "RS", "footwall"),
    "reverse_hanging_wall": (45.0, 90.0, "RS", "hanging_wall"),
}
# explicit depths [km] per Vs30 (test design; the None runs use each model's own default relation)
EXPLICIT_Z = {270.0: (0.5, 2.0), 760.0: (0.05, 0.6)}


def plane_of(magnitude: float, dip: float) -> Plane:
    """Return the test rupture rectangle: width ``3 (M - 3)`` km, length four widths, ``ZTOR`` (design choices)."""
    width = 3.0 * (magnitude - 3.0)
    return Plane(dip, ZTOR, width, 4.0 * width)


def grid_points() -> list[dict[str, Any]]:
    """Return one dict per site of grid 4.1 (every geometry, M, Rrup, Vs30), with exact distances."""
    out: list[dict[str, Any]] = []
    for (name, (dip, rake, mech, side)), m, rrup, vs30 in itertools.product(
        GEOMETRIES.items(), MAGNITUDES, RRUPS, VS30S
    ):
        plane = plane_of(m, dip)
        x = site_at_rrup(plane, rrup, side)
        d = {k: float(v) for k, v in distances(plane, x).items()}
        z1p0, z2p5 = EXPLICIT_Z[vs30]
        out.append(
            {
                "geometry": name,
                "magnitude": m,
                "rake": rake,
                "dip": dip,
                "mechanism": mech,
                "ztor": plane.ztor,
                "width": plane.width,
                "vs30": vs30,
                "z1p0": z1p0,
                "z2p5": z2p5,
                "target_rrup": rrup,
                **d,
            }
        )
    return out


def model_of(k: str) -> Any:
    entry = next(e for e in registry.select(family="gmm") if e.metadata.key == f"gmm.ngaw2.{k}")
    return entry.factory()


def contexts(points: list[dict[str, Any]], *, explicit_z: bool) -> tuple[RuptureContext, SiteContext]:
    """Return batched contexts for ``points`` with z1.0 and z2.5 either explicit or None."""

    def col(name: str) -> jnp.ndarray:
        return jnp.asarray([p[name] for p in points])

    rupture = RuptureContext(
        magnitude=col("magnitude"),
        rake=col("rake"),
        dip=col("dip"),
        ztor=col("ztor"),
        width=col("width"),
        rjb=col("rjb"),
        rrup=col("rrup"),
        rx=col("rx"),
        ry0=col("ry0"),
    )
    site = SiteContext(
        vs30=col("vs30"),
        z1p0=col("z1p0") if explicit_z else None,
        z2p5=col("z2p5") if explicit_z else None,
        vs30_measured=jnp.ones(len(points), dtype=bool),
    )
    return rupture, site


def outside_validity(model: Any, point: dict[str, Any], period: float) -> list[str]:
    """Return the names of the validity items the grid point violates (empty when inside)."""
    values = {
        "magnitude": point["magnitude"],
        "rrup": point["rrup"],
        "rjb": point["rjb"],
        "vs30": point["vs30"],
        "period": period,
    }
    bad = []
    for item in model.metadata.validity:
        v = values.get(item.name)
        if v is None or (item.name == "period" and v == 0):
            continue
        if not item.lo <= v <= item.hi:
            bad.append(item.name)
    return bad


def ours(model: Any, points: list[dict[str, Any]], periods: tuple[float, ...], *, explicit_z: bool) -> Any:
    """Return our ``GMMPrediction`` for ``points`` (all inside validity) at ``periods``."""
    rupture, site = contexts(points, explicit_z=explicit_z)
    im = IMSpec(periods=jnp.asarray(periods), damping=jnp.asarray(0.05))
    return model.predict(rupture, site, im)


def pygmm_scenario(point: dict[str, Any], *, explicit_z: bool, **extra: Any) -> Any:
    import pygmm

    kw: dict[str, Any] = {
        "mag": point["magnitude"],
        "dist_rup": point["rrup"],
        "dist_jb": point["rjb"],
        "dist_x": point["rx"],
        "dist_y0": point["ry0"],
        "dip": point["dip"],
        "mechanism": point["mechanism"],
        "v_s30": point["vs30"],
        "depth_tor": point["ztor"],
        "width": point["width"],
        "vs_source": "measured",
        "on_hanging_wall": False,
    }
    if explicit_z:
        kw["depth_1_0"] = point["z1p0"]
        kw["depth_2_5"] = point["z2p5"]
    kw.update(extra)
    return pygmm.Scenario(**kw)


PYGMM_CLASS = {
    "ask14": "AbrahamsonSilvaKamai2014",
    "bssa14": "BooreStewartSeyhanAtkinson2014",
    "cb14": "CampbellBozorgnia2014",
    "cy14": "ChiouYoungs2014",
    "i14": "Idriss2014",
}


def pygmm_values(k: str, scenario: Any, periods: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return pygmm's ln Y [g] and total ln sigma at ``periods`` (0 is PGA) for one scenario."""
    import pygmm

    m = getattr(pygmm, PYGMM_CLASS[k])(scenario)
    ln_y, sig = [], []
    for t in periods:
        if t == 0:
            ln_y.append(np.log(m.pga))
            sig.append(m.ln_std_pga)
        else:
            ln_y.append(np.log(np.asarray(m.interp_spec_accels([t]))[0]))
            sig.append(np.asarray(m.interp_ln_stds([t]))[0])
    return np.array(ln_y), np.array(sig)


def replace(obj: Any, **kw: Any) -> Any:
    return dataclasses.replace(obj, **kw)
