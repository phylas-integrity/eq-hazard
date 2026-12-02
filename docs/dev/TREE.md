# Directory tree

Planned layout (KICKOFF_FULL.md Appendix B). Every package under src/eqhazard/ exists from Phase 0 with a module docstring naming the phase that fills it.

```text
eq-hazard/
  pyproject.toml uv.lock LICENSE NOTICE THIRD_PARTY_LICENSES.md CLAUDE.md KICKOFF.md KICKOFF_FULL.md CONTRIBUTING.md
  PROGRESS.md BLOCKERS.md README.md phase_gates.seed.json phase_gates.json init.sh .gitignore .gitattributes
  .pre-commit-config.yaml .python-version
  .claude/{settings.json, hooks/, agents/, skills/{gate,handoff}/, rules/{jax.md, hazard.md, tests.md}}
  .github/workflows/{fast.yml, nightly.yml, docs.yml}
  scripts/{gate.py, guard_tests.py, regen_golden.py, license_gate.py, write_table.py, autorun.sh,
           vast/{queue.txt, run_queue.sh}, oracle/{run_openquake.sh, Dockerfile.openquake, cases/},
           figures/{make_readme.py}}
  artifacts/gates/                       # committed gate results; rest of artifacts/ gitignored
  data_external/                         # gitignored; human-supplied licensed data and PDFs
  src/eqhazard/
    __init__.py config.py cli.py
    core/{interfaces.py, units.py}
    registry/{__init__.py, entries.py}   # explicit tuple of ModelEntry; select()
    motion/{motion.py, provenance.py, baseline.py, resample.py, rotate.py, window.py, filters.py}
    io/{peer_at2.py, cosmos.py, text.py, seed.py, hdf5.py}
    im/{sdof.py, response_spectrum.py, rotd.py, scalar.py, duration.py, fourier.py, sa_avg.py}
    gmm/{base.py, ask14.py, bssa14.py, cb14.py, cy14.py, i14.py, logic_tree.py, inputs.py, correlation/{bj08.py}}
    source/{geometry.py, distances.py, msr.py, mfd.py, point.py, area.py, fault.py, rupture.py}
    psha/{integrate.py, curves.py, uhs.py, deagg.py, logic_tree.py, truncation.py}
    target/{cms.py, cs.py, exact_cs.py, sampling.py, code_spectrum.py}
    select/{scaling.py, greedy.py, baker_lee.py, constraints.py, pool.py, ngaw2.py}
    stochastic/{boore_point.py, source_spectrum.py, path.py, site_amp.py, duration_model.py, windows.py,
                rvt.py, rdk/{model.py, predictive.py}, batch.py}
    uq/{logic_tree_mc.py, fractiles.py, laplace.py, sensitivity.py}
    contracts/{schemas.py, versioning.py, fixtures.py, export.py}
    physics/{sw4.py, specfem.py}
    benchmarks/{runner.py, provenance.py, cases/}
    references/{registry.toml, data/}
    testing/{tolerances.py, provenance.py, jaxprs.py, invariants.py, strategies.py, fixtures.py, motions.py}
  tests/
    conftest.py
    harness/ unit/<mirrors src> verification/ invariants/ validation/ ad/ regression/{_golden/} perf/
  docs/{conf.py, index.md, gallery.md, theory/, book/, api/, dev/{CODING_STANDARDS.md, TESTING_STANDARDS.md,
        PROGRESS_TEMPLATE.md, TREE.md}, design/, decisions/{gates.md, harness.md, tolerances.md, deps.md,
        goldens.md, references.md, tooling.md, licensing.md}, _static/img/}
```
