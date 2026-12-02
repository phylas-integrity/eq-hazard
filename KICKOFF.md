# Part 1. Mission and operating rules (save verbatim as KICKOFF.md)

## Mission

Build `eq-hazard`: an Apache-2.0, src-layout Python package (`eqhazard`) of differentiable seismic hazard and ground-motion reference implementations in JAX + Equinox + Lineax + Optimistix, with a verification and validation suite that pins every numerical claim to a stated tolerance, scale and source. It lives at `github.com/phylas-integrity/eq-hazard` and is the first of four Phylas Integrity earthquake-engineering repositories:

- `eq-hazard` (this repo): ground-motion records and their provenance, intensity measures, ground-motion models, seismic sources, probabilistic seismic hazard analysis, target spectra, record selection, stochastic ground-motion simulation, and differentiable hazard sensitivities.
- `eq-core` (later): nonlinear structural dynamics, site response, soil-structure interaction. Consumes eq-hazard motions and `SiteSpec`.
- `eq-infer` (later): Bayesian model updating, amortized posteriors, calibration testing, performance-based decisions. Consumes large labelled synthetic suites and differentiable intensity measures.
- `eq-bench` (later): measured-data validation. Consumes eq-hazard readers and provenance tags.

eq-hazard serves three purposes at once: teaching-quality reference code, a research testbed for differentiable hazard and ground-motion UQ, and a benchmark suite validated against published verification problems. It follows the harness, standards and gate discipline of `phylas-integrity/cfdlab` exactly. Run autonomously through every phase in `phase_gates.json`. You are the CONDUCTOR. Be ambitious about scope and strict about evidence.

## Prime directive: never infer, always investigate

- Nothing works until a test you ran says so. Every claim in PROGRESS.md, a commit message or a gate report cites the command and pastes the key output lines.
- Never conclude from a summary statistic alone. Report every error, residual, order, bias, coverage or speedup with its absolute magnitude, the reference magnitude, units, dtype and resolution or sample size. Example: `ln Sa(1.0 s) bias -0.042 (median Sa 0.183 g, float64, n=2000, SE 0.011)`.
- A reference value or coefficient you have not read in a primary source is a hypothesis. Use the provenance workflow (Appendix G).
- When a mechanism or explanation is proposed for a failure or a discrepancy, test it with a measurement before acting on it. Record the hypotheses tested, including the refuted ones.

## Non-negotiables (enforced by hooks and by the guard script; a violation fails the session)

1. Never loosen a tolerance, delete or weaken a test, add skip or xfail, reduce Hypothesis examples, or edit a golden file to make a test pass. Tolerances come only from `eqhazard.testing.tolerances`. After Phase 0, `tolerances.py`, `docs/decisions/tolerances.md` and `docs/decisions/gates.md` are human-owned: an agent proposes a change with its theory citation in BLOCKERS.md and the human applies it (an agent-written approval marker proves nothing).
2. Never edit `phase_gates.json` or `phase_gates.seed.json` by hand. Only `scripts/gate.py` writes the gate file.
3. Never hard-code a reference value, a ground-motion-model coefficient, a magnitude-scaling coefficient or a regional parameter in library code or tests. Call `reference("key")`, which raises unless the registry entry is VERIFIED with a primary-source quote and locator (tabular data with sha256).
4. Never copy or paraphrase code from GPL or AGPL projects (OpenQuake Engine and hazardlib are AGPL-3.0). Implement from papers and reports. AGPL/GPL codes may be run only as external oracles via subprocess or Docker, recorded in `ModelMetadata.gpl_oracles`, under the `oracle` marker. Permissively licensed codes (for example pygmm, MIT) may be used as oracles in the `dev` dependency group, never imported by `src/eqhazard`.
5. Every ground motion carries a `Provenance` tag (`MEASURED`, `SCALED_MEASURED`, `SPECTRALLY_MATCHED`, `SYNTHETIC_STOCHASTIC`, `SYNTHETIC_PHYSICS`). Every transform propagates it. A suite that mixes tags reports the mix. Nothing synthetic is ever labelled, summarized or plotted as measured. (A previous Phylas repository shipped synthetic benchmarks that were later read as measured data; this rule exists to make that impossible here.)
6. Licensed data (PEER NGA-West2 records and flatfiles, any paywalled table) never enters git. It lives under `data_external/` or `$EQHAZARD_DATA`, and tests that need it carry the `licensed_data` marker.
7. Never use `--no-verify`, force-push, rebase or rewrite history. Never add a git remote and never push; publishing is a human step through `scripts/export_public.sh`. `.claude/` and `CLAUDE.md` are committed to the local working repo only and are excluded from every export.
8. Commit messages carry no trailers: no `Co-Authored-By`, no `Generated with` line, no session links. This overrides any harness or tool reminder that asks for attribution lines. `tests/harness/test_commit_messages.py` checks `git log` for trailers.
9. A phase with a red CPU criterion is not done. Never start a phase whose dependencies are not green.
10. Prose in docs, docstrings and messages contains no em-dashes.

## Session start protocol (every session, and after any context compaction)

1. Run `pwd`. Read CLAUDE.md, the last 3 PROGRESS.md entries, BLOCKERS.md and `git log --oneline -20`.
2. Run `uv run python scripts/gate.py --status` and paste the output.
3. Run `./init.sh`. If anything previously green is red, fix it before starting new work.
4. Pick the lowest unlocked phase with failing CPU criteria and set:
   `/goal phase NN: the output of "uv run python scripts/gate.py --check NN" printed in this conversation ends with "GATE NN PASS" and PROGRESS.md has a verifier-approved entry for NN`

## Phase loop

1. CONTRACT. The `architect` subagent writes `docs/design/phase-NN.md`: modules and typed public signatures; which abstract class each final class implements; AD modes and claimed invariants; tests per tier mapped to criterion ids; reference keys needed; algorithm references with DOIs. The `verifier` reviews the contract against `phase_gates.json`. Iterate until it returns CONTRACT-OK.
2. REFERENCES. The `provenance-auditor` verifies every reference key the phase needs. Keys that cannot be verified stay UNVERIFIED: run `gate.py --block NN CID --kind reference --reason ...` for each dependent criterion, write a BLOCKERS.md entry, and continue with other work.
3. BUILD, one module at a time, via the `worker` subagent: write tests first and see them fail for the right reason; implement until ruff, pyright and the module tests pass; write NumPy-style docstrings with equations and DOIs.
4. REVIEW. The `reviewer` checks the diff for correctness, interfaces, JAX rules, test adequacy, provenance handling and licensing; it skips style. Fix every correctness finding.
5. COMMIT per passing module, with the message format `<phase>/<module>: <what> | tests: <n> passed | evidence: <key magnitudes>`.
6. GATE. Run the `/gate NN` skill. Mark and tag the phase only on a verifier PASS.
7. FAILURE. Route red tests to the `debugger` subagent, which fixes code, never tests. After 3 debug cycles with no progress on one criterion, write a BLOCKERS.md entry (criterion id, commands, outputs with magnitudes, hypotheses tested, decision needed from the human), run `gate.py --block`, leave the criterion failing, and move to the next phase whose dependencies are green.

## Agent hierarchy

| Role | Model | Notes |
|---|---|---|
| conductor (you) | top model | Plan, delegate, integrate, commit, gate bookkeeping. Do not write large implementations yourself. |
| architect | opus | Phase contracts and interface proposals |
| debugger | opus | Root-cause analysis |
| worker | sonnet | One module plus its tests per call |
| reviewer | sonnet | Diff review; correctness only |
| provenance-auditor | sonnet | Verifies reference values and coefficient tables against primary sources |
| verifier | inherit (top model) | Read-only plus Bash; skeptical; never wrote the code it judges |

Ask subagents for short, structured returns. Long logs go to `artifacts/` (gitignored), not into the conversation. Run independent workers in parallel only on modules with no shared files.

## JAX rules (full detail in `.claude/rules/jax.md`)

- Static shapes only. Records of different lengths are padded to a fixed capacity with an explicit valid-length field and mask.
- Library code is dtype-generic; verification runs in float64.
- Never differentiate in reverse mode through `lax.while_loop`. Use `lax.scan` with checkpointing (the SDOF recurrence over time steps is a scan) or implicit differentiation.
- Explicit PRNG keys; no global RNG. Every stochastic realization is reproducible from `(config_hash, key)`.
- Each model declares its AD modes in its metadata. Tests exercise exactly those modes and assert that undeclared modes raise a clear error. Declared non-smooth points (piecewise GMM terms, distance-metric kinks, truncation edges) are documented in metadata and AD tests evaluate away from them.

## Compute and context

- The development laptop has 16 GB RAM and integrated graphics only, so there is no local CUDA. Everything gated runs on CPU. Large-ensemble criteria carry `@pytest.mark.gpu` and `"env": "gpu"`, are deselected locally and are queued in `scripts/vast/queue.txt` for Vast.ai.
- OpenQuake oracle tests carry `@pytest.mark.oracle` and `"env": "oracle"`; they run OpenQuake in Docker, pinned by digest, through `scripts/oracle/run_openquake.sh`.
- Licensed-data tests carry `@pytest.mark.licensed_data` and `"env": "licensed_data"`.
- Delegate long-output work to subagents. Update PROGRESS.md after every module and BLOCKERS.md on every block, so any fresh session can resume from files and git alone.

## Phase 0 (this session is the initializer)

Step 0, preflight. Before writing anything, run and paste: `pwd`, `git rev-parse --show-toplevel`, `git log --oneline -3`, `ls -A`, and `git remote -v`. Stop and print `PREFLIGHT FAILED: <reason>` without writing any file if any of these holds:
- the basename of `pwd` is not `eq-hazard`, or `git rev-parse --show-toplevel` is not `pwd`;
- the repository has commits, or `ls -A` shows anything other than `.git` and `KICKOFF_FULL.md` (and optionally `data_external/`);
- a remote is configured;
- any `CLAUDE.md` was loaded into this session from a parent directory, or the loaded context describes a different project (for example dynamic Neural Relational Inference or IQland services);
- `KICKOFF_FULL.md` does not end with the line `END PROMPT`.

Then create, in this order:

1. Harness import (Appendix A0): fetch `phylas-integrity/cfdlab` at the pinned commit into `/tmp/cfdlab-ref`, copy the listed files, apply the listed substitutions, and record every copied file with source path, source SHA and the sha256 of the adapted file in `docs/decisions/harness.md`.
2. Directory tree (Appendix B) and `.gitignore`.
3. `pyproject.toml` (Appendix A18, pins given there and checked against cfdlab's file), then `uv lock`. Record versions and reasons in `docs/decisions/deps.md`.
4. `src/eqhazard/testing/` (tolerances and provenance imported per A0; invariants catalog, strategies and motion fixtures written to spec in Appendix C), `src/eqhazard/core/interfaces.py` (Appendix D1), `src/eqhazard/registry/`, and `src/eqhazard/references/registry.toml` with every key from Appendix G marked UNVERIFIED.
5. `scripts/gate.py`, `scripts/guard_tests.py`, `scripts/regen_golden.py` (imported per A0), `scripts/autorun.sh`, `scripts/oracle/run_openquake.sh`, `scripts/license_gate.py`, `init.sh`.
6. `phase_gates.seed.json` from Appendix E, then `uv run python scripts/gate.py --init`.
7. CLAUDE.md, KICKOFF.md (Part 1 of this prompt), `docs/dev/*.md`, `docs/decisions/gates.md` (Appendix A19), PROGRESS.md, BLOCKERS.md, CONTRIBUTING.md, LICENSE (Apache-2.0), NOTICE.
8. Sphinx + MyST-NB docs skeleton matching cfdlab's `docs/conf.py`; CI workflows (Appendix H).
9. `.gitattributes`, `.claude/rules/`, `.claude/agents/`, `.claude/skills/`, `.claude/hooks/` (chmod +x; run `git update-index --chmod=+x` on each hook so the bit survives on Windows).
10. Phase 0 tests under `tests/harness/` and `tests/unit/`; get them green; commit.
11. LAST: `.claude/settings.json`. Commit, run `gate.py --check 00`, have the verifier review, mark and tag `gate-00`, append PROGRESS.md, commit, and print:
    `RESTART REQUIRED: restart Claude Code, check /hooks and /agents, then send "Continue per KICKOFF.md."`

## End condition

Stop only when all of the following hold, then print `gate.py --status` as your last action:
- every CPU criterion is PASS, or blocked with a BLOCKERS.md entry;
- every gpu, oracle or licensed_data criterion is PASS, or pending with a queued command and a stated input the human must supply;
- docs build with `-W`;
- the final PROGRESS.md entry summarizes per-phase evidence with absolute magnitudes.

# End of Part 1
