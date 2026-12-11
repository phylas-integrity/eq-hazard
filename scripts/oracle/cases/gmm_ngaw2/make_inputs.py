"""Write ``inputs.csv`` of the OpenQuake oracle case ``gmm_ngaw2`` (contract 5.4): grid 4.1 of the oracle tests.

Run on the host (not in the container): ``python scripts/oracle/cases/gmm_ngaw2/make_inputs.py``. It reuses the geometry
and grid of ``tests/validation/gmm/_oracle.py`` so that the pygmm and OpenQuake comparisons see the same points. One row
per (point, z mode); the periods are the four IMs of the grid. ``z_mode = none`` rows leave z1.0 and z2.5 empty (the
container script then uses OpenQuake's own default relations); explicit rows carry ``z1pt0`` in metres and ``z2pt5`` in
km, the units OpenQuake's site parameters use.
"""

import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tests" / "validation" / "gmm"))
sys.path.insert(0, str(ROOT / "src"))

import _oracle as O  # noqa: E402  (path set above)

COLUMNS = (
    "id",
    "geometry",
    "z_mode",
    "mag",
    "rake",
    "dip",
    "ztor",
    "width",
    "rrup",
    "rjb",
    "rx",
    "ry0",
    "vs30",
    "z1pt0",
    "z2pt5",
)
M_PER_KM = 1000.0  # unit conversion of the TEST DATA for OpenQuake's z1pt0 (metres); not library code


def main() -> None:
    out = pathlib.Path(__file__).with_name("inputs.csv")
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        n = 0
        for z_mode in ("explicit", "none"):
            for p in O.grid_points():
                z1 = p["z1p0"] * M_PER_KM if z_mode == "explicit" else ""
                z2 = p["z2p5"] if z_mode == "explicit" else ""
                w.writerow(
                    [
                        n,
                        p["geometry"],
                        z_mode,
                        p["magnitude"],
                        p["rake"],
                        p["dip"],
                        p["ztor"],
                        p["width"],
                        p["rrup"],
                        p["rjb"],
                        p["rx"],
                        p["ry0"],
                        p["vs30"],
                        z1,
                        z2,
                    ]
                )
                n += 1
    print(f"wrote {out} ({n} rows)")


if __name__ == "__main__":
    main()
