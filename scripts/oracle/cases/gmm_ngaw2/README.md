# OpenQuake oracle case `gmm_ngaw2` (contract phase-03 5.4, P03-C04)

Oracle for the five NGA-West2 GMMs on grid 4.1 (the grid of `tests/validation/gmm/test_pygmm_oracle.py`). OpenQuake
hazardlib is AGPL-3.0 and runs only inside the pinned Docker image; only `artifacts/oracle/gmm_ngaw2.csv` crosses back.

- Inputs: `inputs.csv`, written by `make_inputs.py` (rows: 3 geometries x 7 M x 8 Rrup x 2 Vs30, z explicit then None).
- Run: `python scripts/oracle/cases/gmm_ngaw2/make_inputs.py && scripts/oracle/run_openquake.sh gmm_ngaw2`.
- GSIM classes (hazardlib): `AbrahamsonEtAl2014` (ASK14), `BooreEtAl2014` (BSSA14), `CampbellBozorgnia2014` (CB14),
  `ChiouYoungs2014` (CY14), `Idriss2014` (I14). The `z_mode = none` rows use hazardlib's own default relations
  (`vs30_to_z1pt0_cy14`, `vs30_to_z2pt5_cb14`), so they test OpenQuake's defaults against each model's own default.
- Image digest: pinned by the human in `docs/decisions/deps.md` (`openquake_image_digest = sha256:...`); the digest
  actually used is to be recorded here when the case is first run: `UNRUN, no digest yet`.
- Status: QUEUED. The case could not be run in the build environment (no Docker, no pinned digest), so
  `tests/validation/gmm/test_openquake_oracle.py` fails by design until `artifacts/oracle/gmm_ngaw2.csv` exists
  (it is never skipped). `run.sh` was written against the hazardlib public API without running it; the first run may need
  small adjustments to the context construction (the API changed between hazardlib releases).
