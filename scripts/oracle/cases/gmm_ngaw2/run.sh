#!/usr/bin/env bash
# Runs inside the pinned OpenQuake image (scripts/oracle/run_openquake.sh mounts this case at /case, read-only, and an
# output directory at /out). Reads /case/inputs.csv (written by make_inputs.py) and writes /out/gmm_ngaw2.csv with one row
# per (input row, GSIM, IM): ln mean (ln g), total, inter-event and intra-event standard deviations (ln units).
# OpenQuake is AGPL: nothing but this CSV leaves the container (non-negotiable 4).
set -euo pipefail
python3 - <<'PY'
import csv
import math

import numpy as np
from openquake.hazardlib import const, imt
from openquake.hazardlib.contexts import RuptureContext
from openquake.hazardlib.gsim.abrahamson_2014 import AbrahamsonEtAl2014
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib.gsim.campbell_bozorgnia_2014 import CampbellBozorgnia2014
from openquake.hazardlib.gsim.chiou_youngs_2014 import ChiouYoungs2014
from openquake.hazardlib.gsim.idriss_2014 import Idriss2014
from openquake.hazardlib.site import vs30_to_z1pt0_cy14, vs30_to_z2pt5_cb14

GSIMS = {
    "ask14": AbrahamsonEtAl2014(),
    "bssa14": BooreEtAl2014(),
    "cb14": CampbellBozorgnia2014(),
    "cy14": ChiouYoungs2014(),
    "i14": Idriss2014(),
}
IMTS = {"0": imt.PGA(), "0.2": imt.SA(0.2), "1.0": imt.SA(1.0), "3.0": imt.SA(3.0)}
STD = [const.StdDev.TOTAL, const.StdDev.INTER_EVENT, const.StdDev.INTRA_EVENT]

rows = list(csv.DictReader(open("/case/inputs.csv")))
with open("/out/gmm_ngaw2.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "gsim", "period", "mean_ln_g", "sigma_total", "tau", "phi", "status"])
    for r in rows:
        ctx = RuptureContext()
        ctx.mag = float(r["mag"])
        ctx.rake = float(r["rake"])
        ctx.dip = float(r["dip"])
        ctx.ztor = float(r["ztor"])
        ctx.width = float(r["width"])
        ctx.hypo_depth = float(r["ztor"]) + 0.5 * float(r["width"]) * math.sin(math.radians(float(r["dip"])))
        ctx.rrup = np.array([float(r["rrup"])])
        ctx.rjb = np.array([float(r["rjb"])])
        ctx.rx = np.array([float(r["rx"])])
        ctx.ry0 = np.array([float(r["ry0"])])
        ctx.vs30 = np.array([float(r["vs30"])])
        ctx.vs30measured = np.array([True])
        ctx.sids = np.array([0])
        if r["z1pt0"] == "":
            ctx.z1pt0 = np.array([float(vs30_to_z1pt0_cy14(ctx.vs30)[0])])
            ctx.z2pt5 = np.array([float(vs30_to_z2pt5_cb14(ctx.vs30)[0])])
        else:
            ctx.z1pt0 = np.array([float(r["z1pt0"])])
            ctx.z2pt5 = np.array([float(r["z2pt5"])])
        for name, gsim in GSIMS.items():
            for period, m in IMTS.items():
                try:
                    mean, stds = gsim.get_mean_and_stddevs(ctx, ctx, ctx, m, STD)
                    w.writerow([r["id"], name, period, float(mean[0]), float(stds[0][0]), float(stds[1][0]), float(stds[2][0]), "ok"])
                except Exception as exc:  # outside the GSIM's own limits: logged, the Python test decides
                    w.writerow([r["id"], name, period, "", "", "", "", f"error: {type(exc).__name__}"])
PY
cp /out/gmm_ngaw2.csv /out/gmm_ngaw2.csv.done
