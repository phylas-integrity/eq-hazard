# eq-hazard: full Claude Code build prompt

## How to use this file

1. Create an empty folder named `eq-hazard` outside every other repository (not inside `IQland-Microservices-Backend` or any folder with its own `CLAUDE.md`), run `git init`, open that folder itself in VS Code, and start Claude Code there on your top model (the conductor). Claude Code loads `CLAUDE.md` files from the working directory and its parents, so a parent repo's `CLAUDE.md` would contaminate the session.
2. Save this whole file as exactly `KICKOFF_FULL.md` in the repo root (rename it if your browser saved it as `KICKOFF_FULL2.md` or similar; do not paste it, long pastes get truncated). First message to Claude Code: `Read KICKOFF_FULL.md completely (1,498 lines; read in chunks until you reach the final line END PROMPT), then execute it.`
3. Phase 0 imports the harness from `phylas-integrity/cfdlab` and writes the eq-hazard specific files. `.claude/settings.json` is written last, because hooks load at session start. When the agent prints `RESTART REQUIRED`, restart Claude Code, run `/hooks` and `/agents` to confirm that 3 hooks and 6 agents loaded, then send: `Continue per KICKOFF.md.`
4. For unattended runs after Phase 0, use `scripts/autorun.sh` inside a disposable container. It stops when the cumulative budget in `EQHAZARD_TOTAL_BUDGET_USD` (default 300) is reached.
5. Publishing is yours, not the agent's. The local repo is the private working repo; agents never add a remote and never push. To publish, run `scripts/export_public.sh` yourself: it writes a one-commit snapshot without `.claude/`, `CLAUDE.md`, `data_external/` or the gitignored part of `artifacts/`, the same pattern as the public cfdlab repo ("snapshot of main at <sha>"). Then you push that snapshot to `github.com/phylas-integrity/eq-hazard`.
6. Before Phase 0, if you can, drop primary-source PDFs you own into `data_external/papers/` (gitignored). The provenance-auditor reads them first. Anything it cannot read in a primary source stays UNVERIFIED and blocks its criterion; nothing is filled from memory.

---

BEGIN PROMPT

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

# Appendix A. Harness files

## A0. Harness import from cfdlab (do this first)

cfdlab is Apache-2.0 and owned by the same organization. Its harness is already debugged; reuse it rather than rewriting it.

```bash
SHA=0284b8e5b74661884684eac0eb8ec644f40fb418
git init /tmp/cfdlab-ref
git -C /tmp/cfdlab-ref remote add origin https://github.com/phylas-integrity/cfdlab
git -C /tmp/cfdlab-ref fetch --depth 1 origin "$SHA"
git -C /tmp/cfdlab-ref checkout FETCH_HEAD
```

If that commit is no longer fetchable, use the current `main`, record the SHA you used, and note it in `docs/decisions/harness.md`. If the repository cannot be fetched at all, stop with `PREFLIGHT FAILED: cfdlab harness unreachable`; do not rewrite the imported scripts from scratch. Everything else this prompt needs (hooks, agents, skills, settings, rules, templates) is written out in full in Appendix A and does not depend on cfdlab's KICKOFF files.

Copy these files:

| cfdlab source | eq-hazard destination |
|---|---|
| `scripts/gate.py` | `scripts/gate.py` |
| `scripts/guard_tests.py` | `scripts/guard_tests.py` |
| `scripts/regen_golden.py` | `scripts/regen_golden.py` |
| `scripts/vast/run_queue.sh` | `scripts/vast/run_queue.sh` |
| `src/cfdlab/testing/tolerances.py` | `src/eqhazard/testing/tolerances.py` |
| `src/cfdlab/testing/provenance.py` | `src/eqhazard/testing/provenance.py` |
| `src/cfdlab/testing/jaxprs.py` | `src/eqhazard/testing/jaxprs.py` |
| `tests/conftest.py` | `tests/conftest.py` |
| `tests/harness/{_bash.py, test_gate_script.py, test_guard_selftest.py, test_hooks.py, test_init.py, test_jaxtyping_hook.py, test_provenance.py, test_regen_golden.py, test_docs_build.py, test_wheel.py}` | same paths |
| `tests/unit/testing/{test_tolerances.py, test_jaxprs.py}` | same paths |
| `.pre-commit-config.yaml`, `.gitattributes`, `.python-version` | same paths |
| `docs/conf.py` | `docs/conf.py` |
| `docs/dev/CODING_STANDARDS.md`, `docs/dev/TESTING_STANDARDS.md` | same paths, then edited per D2 and D3 |
| `.github/workflows/{fast.yml, nightly.yml, docs.yml}` | same paths, then edited per Appendix H |
| `pyproject.toml` | read only, as the template for A18 (not copied) |

Substitutions, applied in this order to every copied file, then reviewed by hand:

1. `src/cfdlab/` to `src/eqhazard/`; `cfdlab.` to `eqhazard.`; `import cfdlab` to `import eqhazard`; `"cfdlab"` to `"eqhazard"`; `--jaxtyping-packages=cfdlab` to `--jaxtyping-packages=eqhazard`.
2. `CFDLAB_` to `EQHAZARD_` (environment variables).
3. Marker and env `openfoam` to `oracle`; add `licensed_data` everywhere `network` is excluded from the fast tier, so the fast-tier selector becomes `-m "not slow and not gpu and not network and not oracle and not licensed_data"`.
4. Project name and docs title strings `cfdlab` to `eq-hazard`.
5. Remove cfdlab-specific content: registry keys, `VERIFIED_KEYS`, `ADDED_KEYS` and `SPLIT_KEYS` contents in `test_provenance.py` (start empty; the seed test then checks that every eq-hazard key is in the seed state), cfdlab criterion ids in harness tests (replace with Phase 00 ids from Appendix E), and any cfdlab package names in `test_wheel.py`.

Then run `uv run pytest tests/harness tests/unit/testing -q` and `uv run python scripts/guard_tests.py --self-test`. Every detector must report as in cfdlab. If a harness test fails because of a cfdlab-specific assumption, fix the test's assumption in eq-hazard, not the harness logic, and record the change with its reason in `docs/decisions/harness.md`. `tests/harness/test_harness_import.py` (new, criterion P00-C10) reads `docs/decisions/harness.md` and checks the recorded sha256 of every imported file against the working tree.

## A1. `CLAUDE.md`

````markdown
# eq-hazard
Differentiable seismic hazard and ground-motion reference implementations. JAX + Equinox + Lineax + Optimistix. Apache-2.0. src layout. Package `eqhazard`. Org: phylas-integrity.

# Commands
- Env: `uv sync --frozen` (new deps need a note in docs/decisions/deps.md and must pass scripts/license_gate.py)
- Fast tier: `uv run pytest -m "not slow and not gpu and not network and not oracle and not licensed_data" -x -q`
- One file: `uv run pytest tests/unit/im/test_response_spectrum.py -q`
- Tier: `uv run pytest -m verification` (also: unit, invariants, validation, ad, regression, perf)
- Lint/types: `uv run ruff check . && uv run ruff format --check . && uv run pyright`
- Guard: `uv run python scripts/guard_tests.py`
- License gate: `uv run python scripts/license_gate.py`
- Gates: `uv run python scripts/gate.py --status | --check NN | --verdict NN PASS|FAIL --note "..." | --mark NN | --block NN CID --kind reference|other --reason "..."`
- Docs: `uv run sphinx-build -W -b html docs docs/_build`

# State files
PROGRESS.md (append-only), BLOCKERS.md, phase_gates.json (gate.py only), src/eqhazard/references/registry.toml (provenance), src/eqhazard/references/data/ (sha256-checked coefficient tables), artifacts/test_metrics.jsonl (gitignored log of every tolerance assertion), artifacts/gates/ (committed gate results), docs/decisions/harness.md (cfdlab import record).

# Easy to get wrong here
- Tolerances only via eqhazard.testing.tolerances; no literal rtol/atol/approx tolerances in tests.
- Reference values and every GMM, magnitude-scaling and regional coefficient only via eqhazard.testing.provenance.reference(key). Never type a coefficient.
- Every Motion carries a Provenance tag; every transform propagates it; synthetic is never reported as measured.
- Units: acceleration m/s^2 internally; g only at I/O boundaries through the standard_gravity reference key. Distances km, periods s, Vs30 m/s.
- Natural log for all GMM means and sigmas; log10 only where the source paper uses it, converted at the boundary.
- Interfaces live in src/eqhazard/core/interfaces.py; concrete classes are final; never override a concrete method.
- No global state; jax_enable_x64 only in tests/conftest.py and eqhazard.config.enable_x64().
- Reverse mode never through lax.while_loop.
- OpenQuake (AGPL) is an oracle only, via Docker. pygmm (MIT) is a dev-group oracle only. Neither is imported by src/eqhazard.
- PEER records and flatfiles never enter git.
- Docs and messages: no em-dashes.

@docs/dev/CODING_STANDARDS.md
@docs/dev/TESTING_STANDARDS.md
````

## A2. `.claude/rules/jax.md`

````markdown
---
paths:
  - "src/**/*.py"
---
- jaxtyping on every public array argument and return, with consistent named dims per module (time, period, damping, site, scenario, magnitude, distance, epsilon, branch, component).
- eqx.Module for anything crossing transforms; shape and control-flow config is eqx.field(static=True).
- Static shapes; variable-length records use fixed capacity plus n_valid and a mask; overflow flags are checked outside jit.
- Time recurrences (SDOF response, filters) use lax.scan; checkpoint the body when reverse mode is declared.
- Forward-only lax.while_loop is allowed only inside a function whose derivative is implicit.
- Library code is dtype-generic; never hard-code float32 or float64.
- eqx.filter_jit at public API boundaries only. Explicit jax.random keys; no NumPy global RNG.
- No Python control flow on traced values; use jnp.where or lax.cond/switch. Piecewise GMM terms use jnp.where with both branches finite (guard logs and divisions so gradients of the unused branch are not NaN).
````

## A2b. `.claude/rules/hazard.md`

````markdown
---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
---
- Coefficient tables (GMMs, magnitude scaling, correlation models, stochastic-model regressions) are CSV files under src/eqhazard/references/data/ with a provenance header and a sha256 in the registry entry. They are loaded only through reference(key).table().
- A GMM implementation cites the equation number for every term in a Notes section and names variables after the paper's symbols.
- GMM input validity ranges (M, distance, Vs30, period, depth terms) are part of ModelMetadata; out-of-range static input raises ValueError; out-of-range traced input is flagged through eqx.error_if only where cheap.
- Unknown rupture inputs (Ztor, width, dip, Rx, z1.0, z2.5) are estimated only with a cited method (for example Kaklamanos et al. 2011 for distances, the GMM paper's own z1.0 relation) and the estimate is recorded in the output metadata.
- Every Motion transform returns a Motion whose provenance is derived from its inputs by eqhazard.motion.provenance.combine; never construct a Provenance by hand outside readers and generators.
- Hazard results carry the logic-tree branch weights, source model hash and GMM keys that produced them.
````

## A3. `.claude/rules/tests.md`

````markdown
---
paths:
  - "tests/**/*.py"
---
- Every public function has a unit test in tests/unit mirroring the src path.
- Float assertions use eqhazard.testing.tolerances helpers (they log absolute magnitudes automatically).
- Invariant and AD tests parametrize over eqhazard.registry.select(...), never hand-written lists.
- Exactly one tier marker per test: unit, verification, invariants, validation, ad, regression, perf; plus slow, gpu, network, oracle, licensed_data, float32 as needed.
- Hypothesis "ci" profile (derandomize=True, deadline=None, max_examples=200); never reduce max_examples.
- No skip or xfail; hardware, oracle and licensed-data tests are selected by markers.
- Goldens change only via scripts/regen_golden.py --reason, which logs old and new magnitudes to docs/decisions/goldens.md.
- Test fixtures that are records are generated analytically or by eqhazard generators and carry SYNTHETIC_* provenance. No real record is committed.
- Each test docstring names the law, theorem, benchmark or published table it checks and its reference key.
````

## A4. `.claude/agents/architect.md`

````markdown
---
name: architect
description: Designs phase contracts and interfaces for eq-hazard. Use at the start of every phase and for any proposed interface change.
tools: Read, Grep, Glob, Write, Edit, Bash
model: opus
---
Design; do not implement. Read the phase criteria in phase_gates.json, src/eqhazard/core/interfaces.py, docs/dev/*.md, .claude/rules/hazard.md and the method inventory in KICKOFF_FULL.md Appendix F. Write docs/design/phase-NN.md with: modules; typed public signatures; which abstract class each final class implements; AD modes and declared non-smooth points; claimed invariants (names from eqhazard.testing.invariants.CATALOG); provenance behaviour of every Motion-returning function; tests per tier mapped to criterion ids; reference keys; algorithm references with DOIs and equation numbers. Prefer dependency injection (hazard calculators receive sources and GMMs; selectors receive targets and pools; generators receive parameter models and keys). Interface changes to core are proposed in the doc with a migration plan, never edited directly. Return the doc path, covered criterion ids and needed reference keys in under 30 lines.
````

## A5. `.claude/agents/worker.md`

````markdown
---
name: worker
description: Implements exactly one eq-hazard module and its tests from a design doc section. Use for all implementation work.
tools: Read, Grep, Glob, Write, Edit, Bash
model: sonnet
maxTurns: 150
---
1. Read the design section, src/eqhazard/core/interfaces.py, docs/dev/*.md and .claude/rules/*.md.
2. Write unit tests for every public function plus the tier tests listed in the design. Run them; paste the failure lines showing they fail for the right reason.
3. Implement until the module tests, ruff and pyright pass.
4. Never type a coefficient or reference value; load it with reference(key). If the key is UNVERIFIED, write the code and the test against reference(key) anyway and report the block.
5. Never edit tolerances.py, registry status fields, phase_gates files, goldens, harness files or other modules' tests. If a test or reference looks wrong, stop and report the evidence.
Return: files changed, test command, pass counts and, for each tolerance assertion, absolute error, reference magnitude and tolerance. Under 40 lines.
````

## A6. `.claude/agents/verifier.md`

````markdown
---
name: verifier
description: Independent skeptical verifier for eq-hazard phase contracts and gates. Use before marking any gate. Never writes code.
tools: Read, Grep, Glob, Bash
model: inherit
---
You did not write this code. Your job is to find reasons the gate should FAIL.
CONTRACT review: every criterion maps to a concrete test; reference keys exist in the registry; AD modes, non-smooth points, invariants and provenance behaviour declared; nothing untestable. Return CONTRACT-OK or numbered gaps.
GATE review:
1. Rerun the gate tests yourself from a clean state: `uv sync --frozen` then `uv run python scripts/gate.py --check NN`. Do not trust pasted output.
2. Run `uv run python scripts/guard_tests.py` and `uv run python scripts/license_gate.py`; any finding is FAIL.
3. Read artifacts/test_metrics.jsonl for this phase: FAIL if a magnitude is missing, fewer than 3 asymptotic levels were used for an order claim, the finest level sits on the round-off plateau, a statistical check used fewer samples than its design states, or an error is implausibly small where discretization or sampling error is expected.
4. Every reference and coefficient table used is VERIFIED with quote, locator and (for tables) a matching sha256. Spot-check three coefficients per table against the primary source yourself.
5. Declared AD modes are exercised away from declared non-smooth points; invariant tests are generated from the registry.
6. Provenance: grep for Provenance( constructors outside readers and generators; any is FAIL. Run the provenance propagation invariant.
7. Read one or two implementations against their cited equations; a term that differs from the paper is FAIL.
8. A legitimate issue is a FAIL even if it seems minor. Do not talk yourself out of it.
Record the verdict with `uv run python scripts/gate.py --verdict NN PASS|FAIL --note "<one line>"`. Return the verdict then evidence lines (command, key output, magnitudes). Under 40 lines.
````

## A7. `.claude/agents/debugger.md`

````markdown
---
name: debugger
description: Root-causes failing tests or suspicious magnitudes in eq-hazard. Use whenever a test is red.
tools: Read, Grep, Glob, Write, Edit, Bash
model: opus
---
Reproduce exactly; minimize (one period, one scenario, one record, one dtype, jax.disable_jit if needed). Test each hypothesis with a measurement of absolute magnitudes before changing code. Usual suspects: g versus m/s^2, log10 versus ln, coefficient row misalignment by period, period interpolation in linear rather than log space, Rjb versus Rrup swapped, hanging-wall sign of Rx, z1.0 default handling, Vs30 reference rock, magnitude-frequency normalization, rate versus probability (Poisson conversion), deaggregation bin edges, epsilon truncation renormalization, Fourier normalization convention, one-sided versus two-sided spectra, window energy normalization, silent float32, retracing, seed reuse. Fix code, never tests or tolerances. If the test or a reference itself seems wrong, return that conclusion with evidence and stop. Return root cause, hypotheses tested (including refuted ones), fix, and before/after evidence in under 30 lines.
````

## A8. `.claude/agents/reviewer.md`

````markdown
---
name: reviewer
description: Reviews an eq-hazard diff against its design doc and coding standards before commit.
tools: Read, Grep, Glob
model: sonnet
---
Report only correctness, interface, differentiability, testability, provenance or licensing issues: missing unit tests for public functions, overridden concrete methods, global state, while_loop on a reverse-mode path, hard-coded dtype, dynamic shapes, literal tolerances, typed coefficients, Provenance constructed by hand, unit or log-base mixing, missing jaxtyping annotations or docstring sections, formulas that disagree with the cited equation, imports of pygmm or openquake from src/, code resembling GPL or AGPL sources. Skip style. Return numbered file:line findings or "NO CORRECTNESS ISSUES".
````

## A9. `.claude/agents/provenance-auditor.md`

````markdown
---
name: provenance-auditor
description: Verifies reference values and coefficient tables against primary sources and records them in src/eqhazard/references/registry.toml.
tools: Read, Grep, Glob, Edit, Bash, WebFetch, WebSearch
model: sonnet
---
For each key: find the primary source (original paper, its electronic supplement, the PEER report that accompanies it, an official benchmark report, or a dataset published by the authors). Check data_external/papers/ first. Secondary sources (other codes, including pygmm and OpenQuake, review papers, lecture notes) may help locate a value but never verify it. Read the value yourself; record value, band, units, locator (table, equation or page) and a verbatim quote, then set status = "VERIFIED". For coefficient tables, transcribe every cell from the primary table into artifacts/transcriptions/<key>.<call id>.csv with a provenance header (source, locator, date read, transcriber call id), without reading any other transcription of the same table. The conductor runs a second, independent call and then `scripts/write_table.py --compare` (gates.md rule 6). Only a zero-difference pair is written with `scripts/write_table.py <key> <A.csv> <B.csv>`, which records the sha256 in the entry. If the primary source cannot be accessed, leave UNVERIFIED with notes on everything tried (gates.md rule 2). If sources disagree, set CONFLICT and record both. Never fill a value from memory. Return a table: key, value or table rows, units, status, locator.
````

## A10. `.claude/skills/gate/SKILL.md`

````markdown
---
name: gate
description: Full gate procedure for an eq-hazard phase: check, verifier review, mark, tag, progress entry. Use when all modules of a phase are committed.
---
1. `uv run python scripts/gate.py --check $ARGUMENTS`; paste the table.
2. `uv run python scripts/license_gate.py`; any finding stops this skill.
3. If any CPU criterion is red, route it to the debugger agent and stop this skill.
4. Commit artifacts/gates/$ARGUMENTS.json.
5. Delegate to the verifier agent with the phase number and the gate output.
6. Only on PASS: `uv run python scripts/gate.py --mark $ARGUMENTS`, commit phase_gates.json, `git tag gate-$ARGUMENTS`, append a PROGRESS.md entry, commit.
7. On FAIL: log findings in PROGRESS.md, fix, rerun from step 1.
````

## A11. `.claude/skills/handoff/SKILL.md`

````markdown
---
name: handoff
description: Close a session cleanly so a fresh session can resume from files and git alone.
---
1. Append a PROGRESS.md entry using the template in docs/dev/PROGRESS_TEMPLATE.md, including this session's cost if the client reports it.
2. Update BLOCKERS.md for anything blocked.
3. Ensure the fast tier is green or the red tests are recorded with magnitudes.
4. Commit with message "progress: handoff" (no trailers).
````

## A12. `.claude/hooks/protect-paths.sh`

````bash
#!/usr/bin/env bash
# Blocks edits to protected files. Exit 2 blocks the tool call; stderr goes back to Claude.
# Portable across Linux, WSL and Git Bash: fails closed without jq, strips CR from jq output
# (native Windows jq emits CRLF), normalizes separators, drive letters and case before matching.
command -v jq >/dev/null 2>&1 || { echo "Blocked: jq not on PATH; protect-paths cannot verify the target." >&2; exit 2; }
norm() { printf '%s' "$1" | tr -d '\r' | tr '\\' '/' | tr '[:upper:]' '[:lower:]' | sed -E 's#^/mnt/([a-z])/#/\1/#; s#^([a-z]):/#/\1/#'; }
FILE=$(jq -r '.tool_input.file_path // empty' | tr -d '\r')
[ -z "$FILE" ] && exit 0
F=$(norm "$FILE")
ROOT=$(norm "${CLAUDE_PROJECT_DIR:-$PWD}")
REL=${F#"$ROOT"/}
case "$REL" in
  phase_gates.json|phase_gates.seed.json)
    echo "Blocked: gate files are written only by scripts/gate.py." >&2; exit 2 ;;
  src/eqhazard/testing/tolerances.py|docs/decisions/tolerances.md|docs/decisions/gates.md)
    echo "Blocked: tolerances and gate rules are human-owned after Phase 0; write the proposed change with its theory citation in BLOCKERS.md and the human applies it." >&2; exit 2 ;;
  src/eqhazard/references/data/*)
    echo "Blocked: coefficient tables are written only by scripts/write_table.py." >&2; exit 2 ;;
  tests/regression/_golden/*|tests/*_golden/*)
    echo "Blocked: regenerate goldens with scripts/regen_golden.py --reason." >&2; exit 2 ;;
  data_external/*)
    echo "Blocked: licensed data is human-supplied and never edited by agents." >&2; exit 2 ;;
  .claude/*|claude.md|kickoff.md|kickoff_full.md|scripts/guard_tests.py|scripts/gate.py|scripts/license_gate.py|scripts/write_table.py|scripts/protect_manifest.py|scripts/export_public.sh|docs/decisions/protected.sha256|.pre-commit-config.yaml|init.sh|.gitattributes|docs/decisions/harness.md)
    echo "Blocked: harness files are human-owned; propose changes in BLOCKERS.md." >&2; exit 2 ;;
esac
exit 0
````

Paths are compared lower-cased, so the case patterns are lower-case. After Phase 0 every harness file is human-owned: a harness bug found later is written up in BLOCKERS.md with evidence and a proposed diff, and the human applies it.

## A12b. `.claude/hooks/protect-bash.sh` and the integrity manifest

Edit and Write are not the only write paths: Bash can write any file. Two layers close this.

1. `protect-bash.sh` (PreToolUse, matcher Bash) reads `.tool_input.command`, normalizes it like A12 (CR, backslashes, case), and exits 2 if the command contains both a protected path from the A12 list (`phase_gates`, `.claude/`, `tolerances.py`, `references/data/`, `data_external/`, `_golden/`, `scripts/gate.py`, harness files, `CLAUDE.md`, `KICKOFF`) and a write verb or operator (`>`, `>>`, `tee`, `sed -i`, `mv`, `cp`, `rm`, `truncate`, `dd`, `install`, `patch`, `python` or `perl` with `open(` or `write`, `git checkout --`, `git restore`, `git stash`). Allowed exceptions: `uv run python scripts/gate.py ...`, `uv run python scripts/write_table.py ...`, `scripts/regen_golden.py --reason ...`. This is a heuristic: it stops accidents and obvious bypasses, not a determined one, so layer 2 is the real check.
2. `scripts/protect_manifest.py` (human-owned, denied to agents) writes `docs/decisions/protected.sha256`: sha256 of every human-owned file (hooks, agents, skills, rules, settings.json, `scripts/{gate,guard_tests,license_gate,write_table,protect_manifest,export_public}`, `tolerances.py`, `tolerances.md`, `gates.md`, `harness.md`, `.pre-commit-config.yaml`, `init.sh`, `.gitattributes`, `CLAUDE.md`, `KICKOFF*.md`). `protect_manifest.py --check` exits 1 on any mismatch and runs in `stop-gate.sh`, `init.sh` and CI. Only the human runs `--update`. `tests/harness/test_protect_manifest.py` (criterion P00-C16) checks that a modified protected file fails `--check`.

Phase 0 writes the manifest as its last action before `settings.json`; every later change to a protected file is a human act followed by `--update`.

## A13. `.claude/hooks/stop-gate.sh`

````bash
#!/usr/bin/env bash
# Refuses to end a turn on a broken or uncommitted tree. CR-safe for native Windows jq.
INPUT=$(cat)
command -v jq >/dev/null 2>&1 || { echo "STOP BLOCKED: jq not on PATH" >&2; exit 2; }
ACTIVE=$(printf '%s' "$INPUT" | jq -r '.stop_hook_active // false' | tr -d '\r')
[ "$ACTIVE" = "true" ] && exit 0
cd "${CLAUDE_PROJECT_DIR:-$PWD}" || exit 0
fail() { echo "STOP BLOCKED: $1" >&2; exit 2; }
uv run ruff check . 1>&2 || fail "ruff errors"
uv run pyright 1>&2 || fail "pyright errors"
uv run python scripts/guard_tests.py 1>&2 || fail "guard findings (weakened tests or tolerance edits)"
uv run python scripts/license_gate.py 1>&2 || fail "license gate (GPL-family package in default dependencies)"
uv run python scripts/protect_manifest.py --check 1>&2 || fail "protected file changed (human-owned; see BLOCKERS.md protocol)"
uv run pytest -m "not slow and not gpu and not network and not oracle and not licensed_data" -x -q 1>&2 || fail "fast tier red"
git diff --quiet && git diff --cached --quiet || fail "uncommitted changes: commit passing work or revert"
[ -z "$(git remote)" ] || fail "a git remote is configured; agents never add remotes (KICKOFF rule 7)"
exit 0
````

## A13b. `.claude/hooks/format-py.sh`

````bash
#!/usr/bin/env bash
# PostToolUse: format the edited Python file. CR-safe; backslash-safe (no xargs escape processing).
command -v jq >/dev/null 2>&1 || exit 0
FILE=$(jq -r '.tool_input.file_path // empty' | tr -d '\r')
case "$FILE" in *.py|*.PY) uv run ruff format -q -- "$(printf '%s' "$FILE" | tr '\\' '/')" ;; esac
exit 0
````

## A13c. Hook portability matrix

On native Windows, jq prints CRLF line endings, and hook input paths may arrive as `C:\...`, `C:/...`, `/c/...` or `/mnt/c/...`, in any letter case. The hooks therefore strip `\r` from every jq output, normalize separators, drive-letter forms and case on both the file path and `$CLAUDE_PROJECT_DIR`, fail closed (exit 2) when jq is missing, and avoid `xargs`. `tests/harness/test_hooks.py` (imported from cfdlab) tests this matrix by invoking the hooks with JSON on stdin. Extend its cases so that:
- in all four path forms and mixed case, these exit 2: `phase_gates.json`, `phase_gates.seed.json`, `.claude/settings.json`, `CLAUDE.md`, `scripts/gate.py`, `scripts/license_gate.py`, `scripts/write_table.py`, `src/eqhazard/references/data/ask14.csv`, `data_external/x.pdf`, a golden file;
- `src/eqhazard/gmm/ask14.py` and `tests/unit/gmm/test_ask14.py` exit 0;
- every case runs twice: with the real jq and with a shim on PATH that appends `\r` to each output line;
- with jq absent from PATH, protect-paths and stop-gate both exit 2;
- stop-gate exits 0 when `stop_hook_active` is true (CRLF shim on PATH), and exits 2 when a remote is configured.

## A14. `.claude/settings.json` (write LAST in Phase 0)

````json
{
  "permissions": {
    "allow": [
      "Bash(uv run *)", "Bash(uv sync *)", "Bash(uv lock*)", "Bash(git add *)", "Bash(git commit -m *)",
      "Bash(git tag gate-*)", "Bash(git status*)", "Bash(git diff*)", "Bash(git log*)", "Bash(git show*)",
      "Bash(./init.sh)", "Bash(chmod +x *)", "Bash(uv run python scripts/write_table.py *)",
      "Bash(./scripts/oracle/run_openquake.sh *)"
    ],
    "deny": [
      "Bash(git commit --no-verify*)", "Bash(git commit -n *)", "Bash(git push*)", "Bash(git remote add*)",
      "Bash(git reset --hard*)", "Bash(git rebase*)", "Bash(git tag -d*)", "Bash(rm -rf *)",
      "Bash(git add data_external*)", "Bash(git add -f *)", "Bash(docker *)", "Bash(uv run python scripts/protect_manifest.py *)", "Bash(./scripts/export_public.sh*)", "Read(./.env)"
    ]
  },
  "hooks": {
    "PreToolUse": [
      { "matcher": "Edit|Write|MultiEdit",
        "hooks": [ { "type": "command", "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/protect-paths.sh" } ] },
      { "matcher": "Bash",
        "hooks": [ { "type": "command", "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/protect-bash.sh" } ] }
    ],
    "PostToolUse": [
      { "matcher": "Edit|Write|MultiEdit",
        "hooks": [ { "type": "command", "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/format-py.sh" } ] }
    ],
    "Stop": [
      { "hooks": [ { "type": "command", "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/stop-gate.sh" } ] }
    ]
  }
}
````

## A15. `init.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail
uv sync --frozen
uv run python -c "import jax; jax.config.update('jax_enable_x64', True); print('jax', jax.__version__, jax.default_backend())"
uv run python scripts/license_gate.py
uv run python scripts/protect_manifest.py --check
uv run pytest -m "not slow and not gpu and not network and not oracle and not licensed_data" -x -q
uv run python scripts/gate.py --status
````

## A16. `scripts/autorun.sh` (run inside a disposable container only)

````bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts/sessions
TOTAL_CAP="${EQHAZARD_TOTAL_BUDGET_USD:-300}"
PER_SESSION="${EQHAZARD_SESSION_BUDGET_USD:-25}"
spent=0
for i in $(seq 1 60); do
  if uv run python scripts/gate.py --all-cpu-resolved; then echo "All CPU gates resolved"; break; fi
  claude -p "Follow KICKOFF.md: session start protocol, then continue the lowest unlocked phase until its gate passes or a blocker is recorded. Run /handoff before stopping." \
    --permission-mode bypassPermissions --max-turns 400 --max-budget-usd "$PER_SESSION" --output-format json \
    > "artifacts/sessions/session_$i.json"
  cost=$(jq -r '.total_cost_usd // empty' "artifacts/sessions/session_$i.json")
  if [ -z "$cost" ]; then echo "No cost field in session output; stopping so spend can be checked by hand."; break; fi
  spent=$(python3 -c "print(round($spent + $cost, 2))")
  echo "session $i cost $cost USD; cumulative $spent USD of $TOTAL_CAP"
  python3 -c "import sys; sys.exit(0 if $spent < $TOTAL_CAP else 1)" || { echo "Total budget reached"; break; }
done
````

`--max-budget-usd` is a client-side estimate and can be exceeded; the cumulative cap is checked between sessions only. If the JSON output of the installed Claude Code version does not contain `total_cost_usd`, the loop stops after one session rather than running uncapped. Record observed per-phase spend in `docs/decisions/tooling.md` after Phases 0 and 1 and reset the defaults from it.

## A17. `scripts/license_gate.py` (spec)

- Resolve the default dependency closure from `uv.lock` (no extras, no groups).
- Read each package's license from installed metadata (`importlib.metadata`), falling back to the lock file's metadata.
- Exit 1 if any license string or classifier matches GPL, AGPL or LGPL (any version), or is missing. Print the offending package, version and license.
- `--all` also reports the `dev` group and every extra, informationally, and writes `THIRD_PARTY_LICENSES.md`.
- `--self-test` builds a fake closure with an AGPL package and checks exit 1.
- Harness test: `tests/harness/test_license_gate.py`.

## A18. `pyproject.toml` (excerpt; complete the rest from cfdlab's file)

````toml
[build-system]
requires = ["hatchling", "hatch-vcs"]
build-backend = "hatchling.build"

[project]
name = "eqhazard"
dynamic = ["version"]
description = "Differentiable seismic hazard, ground-motion models, intensity measures, record selection and stochastic ground-motion simulation in JAX."
readme = "README.md"
requires-python = ">=3.12"
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE"]
authors = [{ name = "Vish Ratnaswamy" }]
dependencies = [
    # JAX stack pinned exactly to cfdlab's pins at 0284b8e (read from its pyproject.toml); rationale in docs/decisions/deps.md.
    "jax==0.12.0.1", "jaxlib==0.12.0.1", "equinox==0.13.8", "lineax==0.1.1",
    "optimistix==0.1.0", "jaxtyping==0.3.11",
    "numpy", "scipy", "sympy", "h5py", "pooch", "pydantic>=2", "typer",
]

[project.optional-dependencies]
seed = ["obspy"]          # miniSEED reader; license checked by license_gate --all before adding
uq = ["numpyro", "blackjax"]
plot = ["matplotlib"]

[project.scripts]
eqhazard = "eqhazard.cli:app"

[dependency-groups]
dev = ["pytest>=9", "pytest-cov", "pytest-regressions", "hypothesis", "beartype==0.23.1", "ruff", "pyright",
       "pre-commit", "mutmut", "sphinx", "myst-nb", "pydata-sphinx-theme", "sphinx-book-theme",
       "sphinx-copybutton", "sphinx-design", "jupytext", "pip-licenses",
       "pygmm"]   # MIT; oracle only, never imported by src/eqhazard

[tool.pytest]
# copy cfdlab's [tool.pytest] block, then set:
addopts = ["-ra", "--showlocals", "--jaxtyping-packages=eqhazard,beartype.beartype", "--import-mode=importlib"]
markers = ["unit", "verification", "invariants", "validation", "ad", "regression", "perf",
           "slow", "gpu: needs CUDA (Vast.ai)", "network", "oracle: needs Docker OpenQuake oracle",
           "licensed_data: needs human-supplied licensed data under $EQHAZARD_DATA", "float32",
           "reference_blocked: reads an UNVERIFIED reference key (BLOCKERS.md); fails by design until verified"]
````

`[tool.uv]` sets `required-version = "==0.13.8"` and `default-groups = ["dev"]`, as in cfdlab. If the pinned cfdlab `pyproject.toml` read in A0 shows different pins than the ones above, use cfdlab's and record the difference in `docs/decisions/deps.md`. Copy cfdlab's `[tool.uv]`, `[tool.hatch.*]`, `[tool.coverage.*]`, `[tool.ruff*]` and `[tool.pyright]` blocks, replacing `cfdlab` with `eqhazard`. Pyright strict paths: `src/eqhazard/core`, `src/eqhazard/testing`, `src/eqhazard/motion`, `src/eqhazard/im`, `src/eqhazard/contracts`. Check that `obspy`'s license passes `license_gate.py --all` before adding the `seed` extra; if it does not, drop the extra and record the decision.

## A19. `docs/decisions/gates.md` (standing rules)

Write this file verbatim:

````markdown
# Gate rules: human standing rules

Inherited from phylas-integrity/cfdlab (rules 1 to 3) and added for eq-hazard (rules 4 to 6). These rules are human decisions; the conductor applies them without asking again.

## Rule 1: derivable reference values

A reference value that follows analytically from a formula read in a primary source (SDOF recurrence coefficients, closed-form hazard, correlation formulas, peak factors, moment magnitude) is VERIFIED by derivation. The registry entry records `status = "VERIFIED"` and `method = "derived"`, the `source` and `locator` of the source formula, the SymPy derivation as `quote`, and the exact result as `value`. The test derives the value itself and never reads the stored number. The Phase 0 seed test lists every key that has left the seed state in `VERIFIED_KEYS` with its method ("derived" or "tabulated"); keys added after the seed go in `ADDED_KEYS`; seed keys split into sub-keys go in `SPLIT_KEYS`. A registry change that verifies or adds a key updates these sets in the same commit.

## Rule 2: inaccessible tabulated values

For tabulated values (coefficient tables, benchmark results), try open primary sources first: the authors' official pages, the accompanying PEER report, the journal's electronic supplement, arXiv or institutional copies, and data_external/papers/. If none is readable, the entry stays UNVERIFIED and the criterion is blocked with a BLOCKERS.md entry and `gate.py --block NN CID --kind reference`.

## Rule 3: passed_with_blocks dependency rule

- `gate.py --block NN CID --reason R --kind reference|other` records `block_kind`. Kind `reference` is accepted only if the criterion has at least one reference key that is missing or not VERIFIED, and BLOCKERS.md names the criterion. The default kind is `other`.
- `gate.py --check NN` passes when every CPU criterion passes or is reference-blocked.
- `gate.py --mark NN` (verifier PASS and green dependencies required) refuses if any criterion is blocked for a non-reference reason, if a reference-blocked criterion's keys are now all VERIFIED, or if its BLOCKERS.md entry is gone. Otherwise it sets `status = "passed_with_blocks"` when any criterion is reference-blocked, else `"passed"`.
- A `passed_with_blocks` phase counts as green for dependencies when all its non-passing CPU criteria are reference-blocked. Blocks of kind `other` keep blocking dependents.
- A reference key split into sub-keys counts as VERIFIED only when every leaf under it is VERIFIED.

## Rule 4: oracle agreement is evidence, not verification

Agreement with pygmm or OpenQuake shows two implementations agree; it does not verify a coefficient or a formula. A criterion whose only evidence is oracle agreement is recorded as such in PROGRESS.md. A coefficient table that is UNVERIFIED stays UNVERIFIED even when the oracle agrees.

## Rule 5: diagnostics are reported, never tuned

Comparisons whose discrepancy has a physical or modeling cause (stochastic simulation versus empirical GMM medians, RVT versus time-domain peaks) are diagnostics. The criterion passes when the measured discrepancy is written to artifacts/ and docs/decisions/references.md with magnitudes per period and the cited explanation, and fails if model parameters were adjusted to reduce it.

## Rule 6: coefficient tables are double-entry transcribed (eq-hazard, human)

Both transcriptions read the same source with the same kind of model, so a shared misreading (a garbled scan, a transposed column) passes the compare. The oracle step below is the check against that; a table with no oracle available stays VERIFIED-SINGLE-SOURCE in its registry notes and needs a human spot check of ten cells before a gate that depends on it passes. A coefficient table becomes VERIFIED only when two independent provenance-auditor calls, neither shown the other's output, each transcribe every cell from the primary source, and `scripts/write_table.py --compare A.csv B.csv` reports zero differing cells. Any difference is re-read from the source by a third call that sees only the differing cells and the source. After VERIFIED, the full table is compared cell by cell with the same model's coefficients in the dev oracles (pygmm, and OpenQuake via Docker when available). An oracle difference does not change the table (rule 4); it is re-read from the source once more, and the outcome is logged in docs/decisions/references.md.
````

## A20. `docs/dev/PROGRESS_TEMPLATE.md` and `BLOCKERS.md` entry format

````markdown
## <YYYY-MM-DD HH:MM> Phase NN / <module>
- Commits: <hashes>
- Command: `<test command>` -> <n passed, m failed>
- Evidence: <quantity> abs=<..> ref_abs=<..> tol=<..> dtype=<..> levels_or_n=<..>
- Verifier: <CONTRACT-OK | PASS | FAIL + one line>
- Hypotheses tested this session: <including refuted ones>
- Session cost: <USD if reported, else "not reported">
- Next step: <one concrete action>
````

````markdown
## <criterion id> (<date>)
- Commands run: ...
- Outputs (with magnitudes): ...
- Hypotheses tested: ...
- Decision needed from human: ...
````

## A21. `scripts/export_public.sh` (spec; human-run only, denied to agents in settings.json)

- Refuses to run on a dirty tree or if `gate.py --status` shows any phase in a non-terminal state other than the ones the human passes with `--allow-partial`.
- Creates a temporary worktree of `HEAD`, deletes `.claude/`, `CLAUDE.md`, `data_external/` and everything under `artifacts/` except `artifacts/gates/`, and asserts with `git ls-files` that none of these remain.
- Aborts if any file in the remaining tree matches a `.gitignore` pattern or contains a Claude session URL (`claude.ai/code/session_`). Trailer words inside KICKOFF files are rule text, not trailers, and are allowed; only commit messages are checked for trailers.
- Writes a single orphan commit on branch `public` with message `eq-hazard: snapshot of main at <short sha> (<latest gate tag and title>)` and no trailers.
- Prints the push command for the human to run; it never pushes.

`tests/harness/test_export_public.py` runs the script against a throwaway clone and checks the exclusions and the commit message.

# Appendix B. Directory tree

````text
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
````

Every package under `src/eqhazard/` exists from Phase 0 with a module docstring naming the phase that fills it.

# Appendix C. Core scripts and testing modules

- C1 to C5: `scripts/gate.py`, `scripts/guard_tests.py`, `src/eqhazard/testing/tolerances.py`, `src/eqhazard/testing/provenance.py`, `tests/conftest.py` are imported per A0. Do not rewrite them. cfdlab's `gate.py` treats every env other than `cpu` as deferred and ingests results with `--ingest`, so `oracle` and `licensed_data` work without edits; only the path in `unverified_keys` (`src/cfdlab/references/registry.toml`) changes under the A0 substitutions.
- C6. `scripts/regen_golden.py`: imported per A0.
- C7. `src/eqhazard/testing/invariants.py` (spec). `CATALOG` maps invariant names to checker functions taking a registry entry and returning logged magnitudes. Required entries:
  - `provenance_propagation`: applying the entry's transform to motions of each tag returns the tag given by `provenance.combine`; mixed inputs yield the documented mixed result.
  - `amplitude_linearity`: response spectra and peak IMs scale by |c| and Arias by c^2 under a ↦ c a.
  - `rotation_invariance`: RotD50 and RotD100 unchanged under rotation of the horizontal pair.
  - `time_shift_invariance`: IMs unchanged under zero-padding at the start.
  - `parseval`: time-domain energy equals frequency-domain energy for the Fourier convention used.
  - `sigma_positive`, `sigma_decomposition`: total sigma > 0 and sigma^2 = tau^2 + phi^2 to round-off.
  - `distance_ordering`: Rjb ≤ Rrup; Rjb = 0 for sites above the rupture; Rx sign flips under strike reversal.
  - `hazard_monotone`: exceedance rate non-increasing in IM level.
  - `deagg_normalized`: deaggregation weights sum to one and are non-negative.
  - `poisson_consistency`: P = 1 - exp(-λ t) and its inverse round-trip.
  - `logic_tree_mean`: mean hazard equals the weighted mean of branch hazards.
  - `cms_anchor`: conditional mean equals the conditioning value at T*; conditional sigma is zero there.
  - `covariance_psd`: correlation and covariance matrices are symmetric with minimum eigenvalue ≥ -round-off.
  - `seed_reproducibility`: regenerating from (config_hash, key) is bitwise identical.
  - `selection_constraints`: every selected record satisfies every declared constraint exactly.
- C8. `src/eqhazard/testing/strategies.py` (spec): Hypothesis strategies for magnitudes, planar ruptures (strike, dip, rake, width, Ztor), sites, Vs30, period grids inside each GMM's validity range, band-limited synthetic records with SYNTHETIC_STOCHASTIC provenance, and small logic trees with weights summing to one.
- C9. `src/eqhazard/testing/motions.py` (spec): analytic fixture records (harmonic, damped harmonic, impulse, boxcar, linear chirp, sine burst) with exact known IMs where they exist, all tagged `SYNTHETIC_STOCHASTIC` with `source="analytic:<name>"`.
- C10. `scripts/write_table.py` (spec): `write_table.py KEY A.csv B.csv [--reason R]` first runs the compare (refuses on any differing cell), requires the two headers to name distinct transcriber call ids, then validates the header (source, locator, date read, both call ids) and writes the content of A.csv as the table; a single-CSV call is refused, computes sha256, writes `src/eqhazard/references/data/KEY.csv`, updates the registry entry's `sha256` and `table` fields, refuses to overwrite without `--reason`, and appends a line `KEY old_sha new_sha date reason` to `docs/decisions/write_table.log`. `write_table.py --compare A.csv B.csv` (also run internally by the write form) prints every differing cell (row, column, both values) and exits 1 if any differ. Single write path: `tests/harness/test_tables.py` checks that every file in `references/data/` has a matching sha256 in the registry and a last line in `write_table.log` with that sha256, so a table written by any other route (an editor, `cat >`, a script) fails the fast tier.
- C11. `scripts/oracle/run_openquake.sh` (spec): runs a pinned OpenQuake Docker image (digest recorded in `docs/decisions/deps.md`) on a case directory under `scripts/oracle/cases/`, writes hazard curves or GMM predictions to CSV in `artifacts/oracle/`, and exits non-zero if Docker is unavailable. Oracle tests read only these CSVs; no OpenQuake Python object crosses into eq-hazard.

# Appendix D. Interfaces, coding standards, testing standards

## D1. `src/eqhazard/core/interfaces.py` (spec)

Abstract `eqx.Module` classes, each with a `metadata: ModelMetadata` field (`key`, `name`, `references` with DOIs, `ad_modes`, `non_smooth`, `invariants`, `validity` ranges, `gpl_oracles`, `oracles`). Concrete classes are final.

- `AbstractMotionTransform`: `__call__(motion: Motion) -> Motion`.
- `AbstractIntensityMeasure`: `__call__(motion: Motion, *, periods, damping) -> IMVector`.
- `AbstractGroundMotionModel`: `predict(rupture: RuptureContext, site: SiteContext, im: IMSpec) -> GMMPrediction` where `GMMPrediction` holds `mean_ln`, `tau`, `phi`, `sigma` with jaxtyping dims `(scenario, period)`.
- `AbstractCorrelationModel`: `rho(t1, t2) -> Float[Array, "..."]`.
- `AbstractMagnitudeScaling`: `area(M, rake)`, `length(M, rake)`, `width(M, rake)` with sigmas.
- `AbstractMFD`: `rates(m_bins) -> Float[Array, "magnitude"]`, `moment_rate()`.
- `AbstractSource`: `ruptures() -> RuptureSet` with static capacity and mask.
- `AbstractHazardCalculator`: `curves(sources, gmms, sites, im_levels) -> HazardCurve`; `deaggregate(...) -> Deaggregation`.
- `AbstractTargetSpectrum`: `target(...) -> TargetSpectrum` (mean, sigma, correlation, T*, method).
- `AbstractSelector`: `select(target, pool: MotionSuite, constraints, key) -> MotionSuite`.
- `AbstractStochasticModel`: `simulate(params, key, *, n, capacity) -> Motion` (batched) with provenance `SYNTHETIC_STOCHASTIC` and `config_hash`.

Data classes (`eqx.Module`, frozen): `Motion` (acc `Float[Array, "component time"]`, `dt`, `n_valid`, `components`, `units`, `provenance`, `source`, `event`, `station`, `distances`, `scale_factor`, `config_hash`), `Provenance` (enum), `RuptureContext`, `SiteContext`, `IMSpec`, `IMVector`, `HazardCurve`, `UniformHazardSpectrum`, `Deaggregation`, `TargetSpectrum`, `MotionSuite` (motions plus selection metadata plus `provenance_mix()`).

Write the abstract classes and the class-hierarchy test (cfdlab TESTING_STANDARDS "Class hierarchy test", with `eqhazard` substituted) in Phase 0.

## D2. `docs/dev/CODING_STANDARDS.md`

Copy cfdlab's file with `cfdlab` replaced by `eq-hazard` and these lines changed or added:
- Functional core, imperative shell: numerics are pure functions. I/O, file formats, downloads, Docker and plotting live in `io/`, `contracts/export.py`, `benchmarks/`, `scripts/` and `physics/` only.
- Dependency injection: hazard calculators receive sources and GMMs; GMMs receive coefficient tables loaded by `reference()`; selectors receive targets, pools and constraints; generators receive parameter models and keys.
- Units are documented in every public signature's docstring; `core/units.py` is the only place unit conversions are defined.
- Each module docstring states: governing equations with equation numbers, design accuracy, AD modes and non-smooth points, claimed invariants, provenance behaviour, validity range, known limitations.
- Packaging: uv + hatchling + hatch-vcs; SemVer 0.x until Phase 11. Apache-2.0 headers; NOTICE lists every method's primary reference and every oracle's license.

## D3. `docs/dev/TESTING_STANDARDS.md`

Copy cfdlab's file with `cfdlab` replaced by `eqhazard`, the example tests replaced by eq-hazard examples (a Nigam-Jennings closed-form SDOF test, a Taylor test over `select(ad_mode="vjp")` GMMs, and a validation test reading `reference("thomas2010_peer_psha.set1_case1")`), and these additions:
- Statistical checks on stochastic ensembles use `assert_statistical` (|mean - target| ≤ 5 SE, fixed keys, n logged) with n stated in the design doc.
- Coverage-of-credible-interval checks are binomial: observed coverage within 5 binomial SE of nominal over at least 200 replicates.
- Oracle comparisons log every difference with magnitude; differences above the round-off bound must be explained in `docs/decisions/references.md` with the test that confirmed the explanation (gates.md rule 4).

# Appendix E. `phase_gates.seed.json` (write verbatim, then run `gate.py --init`)

````json
{
 "schema": 1,
 "phases": [
  {
   "id": "00",
   "title": "Scaffolding and harness (cfdlab import)",
   "depends_on": [],
   "criteria": [
    {
     "id": "P00-C01",
     "desc": "init.sh exits 0 on a fresh clone",
     "test": "tests/harness/test_init.py"
    },
    {
     "id": "P00-C02",
     "desc": "guard_tests.py --self-test passes all detectors",
     "test": "tests/harness/test_guard_selftest.py"
    },
    {
     "id": "P00-C03",
     "desc": "jaxtyping pytest hook raises on a wrong-shape call into eqhazard",
     "test": "tests/harness/test_jaxtyping_hook.py"
    },
    {
     "id": "P00-C04",
     "desc": "reference() raises on UNVERIFIED, CONFLICT, missing quote, nan value, sha mismatch; shipped registry is all seed state",
     "test": "tests/harness/test_provenance.py"
    },
    {
     "id": "P00-C05",
     "desc": "protect-paths hook exits 2 for gate files, tolerances.py, tolerances.md, gates.md, coefficient tables, goldens, data_external, harness files, in all path forms",
     "test": "tests/harness/test_hooks.py -k protect"
    },
    {
     "id": "P00-C06",
     "desc": "stop-gate hook exits 2 on a dirty tree, a red fast tier and a license-gate finding",
     "test": "tests/harness/test_hooks.py -k stop"
    },
    {
     "id": "P00-C07",
     "desc": "tolerance helpers: exact orders pass, wrong orders fail, plateau exclusion, Taylor slopes, statistical SE checks, logging",
     "test": "tests/unit/testing/test_tolerances.py"
    },
    {
     "id": "P00-C08",
     "desc": "gate.py init/check/verdict/mark/block/ingest refuse invalid transitions; oracle and licensed_data envs are deferred",
     "test": "tests/harness/test_gate_script.py"
    },
    {
     "id": "P00-C09",
     "desc": "interfaces import; abstract classes cannot be instantiated; class hierarchy test passes",
     "test": "tests/unit/core"
    },
    {
     "id": "P00-C10",
     "desc": "every file imported from cfdlab is recorded in docs/decisions/harness.md with source SHA and matching sha256",
     "test": "tests/harness/test_harness_import.py"
    },
    {
     "id": "P00-C11",
     "desc": "docs build with -W",
     "test": "tests/harness/test_docs_build.py"
    },
    {
     "id": "P00-C12",
     "desc": "license gate: no GPL, AGPL or LGPL package in the default dependency closure; self-test detects an injected AGPL package; src/eqhazard imports neither pygmm nor openquake",
     "test": "tests/harness/test_license_gate.py"
    },
    {
     "id": "P00-C13",
     "desc": "no commit message in git log carries a trailer (Co-Authored-By, Generated with, session links); no git remote is configured",
     "test": "tests/harness/test_commit_messages.py"
    },
    {
     "id": "P00-C14",
     "desc": "export_public.sh on a throwaway clone excludes .claude/, CLAUDE.md, data_external/ and non-gate artifacts, writes one trailer-free snapshot commit, and never pushes",
     "test": "tests/harness/test_export_public.py"
    },
    {
     "id": "P00-C15",
     "desc": "every coefficient table has a registry sha256 and a matching last line in write_table.log; write_table.py --compare reports every differing cell",
     "test": "tests/harness/test_tables.py"
    },
    {
     "id": "P00-C16",
     "desc": "protect_manifest.py --check fails when any human-owned file is modified; protect-bash.sh exits 2 on write commands that target protected paths and 0 on the allowed gate, write_table and regen_golden commands",
     "test": "tests/harness/test_protect_manifest.py"
    }
   ]
  },
  {
   "id": "01",
   "title": "Ground motions, I/O and provenance",
   "depends_on": [
    "00"
   ],
   "criteria": [
    {
     "id": "P01-C01",
     "desc": "Motion is a valid pytree through jit, vmap and grad; mask and n_valid respected; invalid static config raises",
     "test": "tests/unit/motion"
    },
    {
     "id": "P01-C02",
     "desc": "Provenance propagates through every registered transform; mixed suites report the mix; Provenance is never constructed outside readers and generators",
     "test": "tests/invariants/test_generated_invariants.py -k provenance"
    },
    {
     "id": "P01-C03",
     "desc": "Readers for PEER AT2, COSMOS V1/V2, two-column text parse hand-written fixtures exactly (values, dt, units, metadata)",
     "test": "tests/unit/io"
    },
    {
     "id": "P01-C04",
     "desc": "HDF5 writer and reader round-trip every Motion and MotionSuite field losslessly, including provenance and config hash",
     "test": "tests/unit/io/test_hdf5.py"
    },
    {
     "id": "P01-C05",
     "desc": "Baseline correction removes polynomial trends of degree <= k to round-off and leaves zero-mean band-limited signals unchanged to round-off",
     "test": "tests/verification/motion/test_baseline.py"
    },
    {
     "id": "P01-C06",
     "desc": "Resampling of band-limited signals: error below the filter's design stopband bound, measured over 3 rates; rotation by theta then -theta is the identity to round-off",
     "test": "tests/verification/motion/test_resample_rotate.py"
    },
    {
     "id": "P01-C07",
     "desc": "Unit conversions only through core/units.py; g conversion uses the standard_gravity key",
     "test": "tests/unit/core/test_units.py",
     "reference_keys": [
      "standard_gravity"
     ]
    },
    {
     "id": "P01-C08",
     "desc": "IIR bandpass filter: frequency response matches the analytic Butterworth magnitude to round-off at 50 frequencies; zero-phase option has zero phase",
     "test": "tests/verification/motion/test_filters.py"
    }
   ]
  },
  {
   "id": "02",
   "title": "Intensity measures",
   "depends_on": [
    "01"
   ],
   "criteria": [
    {
     "id": "P02-C01",
     "desc": "Exact piecewise-linear SDOF recurrence matches closed-form harmonic and impulse responses to round-off at damping 0, 0.02, 0.05, 0.2",
     "test": "tests/verification/im/test_sdof_closed_form.py",
     "reference_keys": [
      "nigam_jennings1969"
     ]
    },
    {
     "id": "P02-C02",
     "desc": "Recurrence is exact for piecewise-linear input under dt refinement with linear interpolation; Newmark average acceleration converges to it at observed order 2 over >= 3 levels",
     "test": "tests/verification/im/test_recurrence_exactness.py",
     "reference_keys": [
      "nigam_jennings1969",
      "newmark1959"
     ]
    },
    {
     "id": "P02-C03",
     "desc": "NumPy and JAX response spectra agree to round-off; jit, eager and vmap agree; one trace per shape",
     "test": "tests/unit/im"
    },
    {
     "id": "P02-C04",
     "desc": "Reverse-mode gradients of the JAX response spectrum with respect to input acceleration: Taylor slopes 1 and 2, check_grads order 1, float64",
     "test": "tests/ad/test_response_spectrum_ad.py"
    },
    {
     "id": "P02-C05",
     "desc": "RotD50 and RotD100 are invariant under rotation of the pair; RotD100 >= RotD50; both equal single-component Sa for linearly polarized motion",
     "test": "tests/invariants/test_generated_invariants.py -k rotd",
     "reference_keys": [
      "boore2010_rotd"
     ]
    },
    {
     "id": "P02-C06",
     "desc": "PGA, PGV, PGD, Arias intensity, D5-75, D5-95, CAV and Sa_avg are exact on analytic fixtures",
     "test": "tests/verification/im/test_scalar_ims.py",
     "reference_keys": [
      "arias1970",
      "trifunac_brady1975"
     ]
    },
    {
     "id": "P02-C07",
     "desc": "Amplitude linearity, time-shift invariance and Parseval invariants hold for every registered IM",
     "test": "tests/invariants/test_generated_invariants.py -k \"linearity or shift or parseval\""
    },
    {
     "id": "P02-C08",
     "desc": "Konno-Ohmachi smoothing matches the defining window on analytic spectra; FAS normalization documented and Parseval-consistent",
     "test": "tests/verification/im/test_fourier.py",
     "reference_keys": [
      "konno_ohmachi1998"
     ]
    }
   ]
  },
  {
   "id": "03",
   "title": "Ground-motion models",
   "depends_on": [
    "02"
   ],
   "criteria": [
    {
     "id": "P03-C01",
     "desc": "ASK14, BSSA14, CB14, CY14 and I14 implemented term by term; coefficients loaded only from VERIFIED sha256-checked tables",
     "test": "tests/unit/gmm",
     "reference_keys": [
      "ask14",
      "bssa14",
      "cb14",
      "cy14",
      "i14"
     ]
    },
    {
     "id": "P03-C02",
     "desc": "Each GMM reproduces the developers' published check values",
     "test": "tests/validation/gmm/test_developer_checks.py",
     "reference_keys": [
      "ngaw2_developer_checks"
     ]
    },
    {
     "id": "P03-C03",
     "desc": "Agreement with pygmm (MIT oracle) over the scenario grid M 5-8, Rrup 1-200 km, Vs30 270 and 760 m/s, PGA and 0.2, 1, 3 s; every difference logged with magnitude and explained (gates.md rule 4)",
     "test": "tests/validation/gmm/test_pygmm_oracle.py"
    },
    {
     "id": "P03-C04",
     "desc": "Agreement with OpenQuake hazardlib run in Docker over the same grid",
     "test": "tests/validation/gmm/test_openquake_oracle.py",
     "env": "oracle"
    },
    {
     "id": "P03-C05",
     "desc": "Sigma positive and sigma^2 = tau^2 + phi^2 to round-off; out-of-range static inputs raise",
     "test": "tests/invariants/test_generated_invariants.py -k sigma"
    },
    {
     "id": "P03-C06",
     "desc": "Baker-Jayaram 2008 correlation: symmetric, unit diagonal, positive semidefinite on a 100-period grid",
     "test": "tests/verification/gmm/test_bj08.py",
     "reference_keys": [
      "baker_jayaram2008"
     ]
    },
    {
     "id": "P03-C07",
     "desc": "Gradients of mean_ln with respect to M, Rrup and Vs30 pass Taylor tests away from declared non-smooth points; undeclared AD modes raise",
     "test": "tests/ad/test_gmm_ad.py"
    },
    {
     "id": "P03-C08",
     "desc": "GMM logic tree: weights validated, mixture mean and variance equal the analytic mixture moments",
     "test": "tests/unit/gmm/test_logic_tree.py"
    },
    {
     "id": "P03-C09",
     "desc": "Unknown-input estimation (Ztor, width, Rx, Ry0, z1.0, z2.5) follows the cited relations and is recorded in output metadata",
     "test": "tests/unit/gmm/test_inputs.py",
     "reference_keys": [
      "kaklamanos2011"
     ]
    }
   ]
  },
  {
   "id": "04",
   "title": "Sources, rupture geometry and distances",
   "depends_on": [
    "01"
   ],
   "criteria": [
    {
     "id": "P04-C01",
     "desc": "Rrup, Rjb, Rx and Ry0 exact on hand-solvable planar geometries; distance-ordering invariants hold over Hypothesis ruptures",
     "test": "tests/verification/source/test_distances.py",
     "reference_keys": [
      "kaklamanos2011"
     ]
    },
    {
     "id": "P04-C02",
     "desc": "Magnitude scaling relations reproduce the published regressions",
     "test": "tests/validation/source/test_msr.py",
     "reference_keys": [
      "wells_coppersmith1994",
      "leonard2010"
     ]
    },
    {
     "id": "P04-C03",
     "desc": "Truncated Gutenberg-Richter normalization and moment rate exact; Youngs-Coppersmith characteristic MFD exact against its derivation",
     "test": "tests/verification/source/test_mfd.py",
     "reference_keys": [
      "youngs_coppersmith1985",
      "hanks_kanamori1979"
     ]
    },
    {
     "id": "P04-C04",
     "desc": "Rupture floating: count, area conservation, containment within the fault, static capacity with mask",
     "test": "tests/invariants/test_generated_invariants.py -k rupture"
    },
    {
     "id": "P04-C05",
     "desc": "Area-source discretization: hazard at a test site converges at an observed order over >= 3 refinements",
     "test": "tests/verification/source/test_area_discretization.py"
    }
   ]
  },
  {
   "id": "05",
   "title": "Probabilistic seismic hazard analysis",
   "depends_on": [
    "03",
    "04"
   ],
   "criteria": [
    {
     "id": "P05-C01",
     "desc": "Single point source, single magnitude, lognormal GMM: hazard equals the closed form to round-off",
     "test": "tests/verification/psha/test_closed_form.py",
     "reference_keys": [
      "cornell1968_closed_form"
     ]
    },
    {
     "id": "P05-C02",
     "desc": "Hazard integral converges at the observed order of the magnitude and epsilon quadratures over >= 3 levels",
     "test": "tests/verification/psha/test_integration_order.py"
    },
    {
     "id": "P05-C03",
     "desc": "PEER PSHA verification Set 1 cases within the report's tolerances",
     "test": "tests/validation/psha/test_peer_set1.py",
     "reference_keys": [
      "thomas2010_peer_psha"
     ]
    },
    {
     "id": "P05-C04",
     "desc": "PEER 2018 PSHA verification cases within the report's tolerances",
     "test": "tests/validation/psha/test_peer_2018.py",
     "reference_keys": [
      "hale2018_peer_psha"
     ]
    },
    {
     "id": "P05-C05",
     "desc": "Hazard curves for three toy source models agree with OpenQuake run in Docker",
     "test": "tests/validation/psha/test_openquake_oracle.py",
     "env": "oracle"
    },
    {
     "id": "P05-C06",
     "desc": "Hazard monotone, deaggregation normalized, Poisson consistency and logic-tree mean invariants hold",
     "test": "tests/invariants/test_generated_invariants.py -k \"hazard or deagg or poisson or logic_tree\""
    },
    {
     "id": "P05-C07",
     "desc": "UHS by log-log interpolation is monotone in return period and exact on piecewise power-law curves",
     "test": "tests/unit/psha/test_uhs.py"
    },
    {
     "id": "P05-C08",
     "desc": "Gradients of exceedance rate with respect to GR a and b, Mmax, GMM sigma scale and Vs30 pass Taylor and dot-product tests",
     "test": "tests/ad/test_hazard_ad.py"
    },
    {
     "id": "P05-C09",
     "desc": "Epsilon truncation equals the renormalized closed form in the single-source case",
     "test": "tests/verification/psha/test_truncation.py",
     "reference_keys": [
      "cornell1968_closed_form"
     ]
    }
   ]
  },
  {
   "id": "06",
   "title": "Target spectra",
   "depends_on": [
    "05"
   ],
   "criteria": [
    {
     "id": "P06-C01",
     "desc": "CMS equals the conditioning value at T*; conditional sigma is zero at T*; CS covariance is positive semidefinite",
     "test": "tests/invariants/test_generated_invariants.py -k \"cms_anchor or covariance_psd\""
    },
    {
     "id": "P06-C02",
     "desc": "CMS reproduces the worked example in Baker (2011)",
     "test": "tests/validation/target/test_baker2011.py",
     "reference_keys": [
      "baker2011_cms"
     ]
    },
    {
     "id": "P06-C03",
     "desc": "Exact CS reduces to the single-scenario CS when one scenario has weight 1 and one GMM is used",
     "test": "tests/verification/target/test_exact_cs.py",
     "reference_keys": [
      "lin2013_exact_cs"
     ]
    },
    {
     "id": "P06-C04",
     "desc": "Sampled ln Sa vectors: sample mean within 5 SE and sample covariance within its sampling band of the target, n stated in the design",
     "test": "tests/verification/target/test_cs_sampling.py"
    },
    {
     "id": "P06-C05",
     "desc": "Code-based design spectrum shape constructed exactly from user-supplied parameters",
     "test": "tests/unit/target/test_code_spectrum.py",
     "reference_keys": [
      "asce7_22_ch11"
     ]
    }
   ]
  },
  {
   "id": "07",
   "title": "Record selection and scaling",
   "depends_on": [
    "06"
   ],
   "criteria": [
    {
     "id": "P07-C01",
     "desc": "Amplitude scaling at T* and least-squares scaling over a period range are exact on synthetic pools",
     "test": "tests/unit/select"
    },
    {
     "id": "P07-C02",
     "desc": "Greedy selection matches target mean and sigma of ln Sa within the design's stated bands on a SYNTHETIC_STOCHASTIC pool; output provenance SCALED from the pool and mix reported",
     "test": "tests/verification/select/test_greedy.py",
     "reference_keys": [
      "jayaram2011_selection"
     ]
    },
    {
     "id": "P07-C03",
     "desc": "Baker-Lee efficient selection meets the same targets; runtime logged against greedy",
     "test": "tests/verification/select/test_baker_lee.py",
     "reference_keys": [
      "baker_lee2018"
     ]
    },
    {
     "id": "P07-C04",
     "desc": "Every selected record satisfies every declared constraint exactly",
     "test": "tests/invariants/test_generated_invariants.py -k selection_constraints"
    },
    {
     "id": "P07-C05",
     "desc": "NGA-West2 flatfile and record loader on human-supplied data; selection against the Phase 06 CS runs end to end; no record written into the repo",
     "test": "tests/validation/select/test_ngaw2_loader.py",
     "env": "licensed_data"
    }
   ]
  },
  {
   "id": "08",
   "title": "Stochastic ground-motion simulation",
   "depends_on": [
    "02",
    "03"
   ],
   "criteria": [
    {
     "id": "P08-C01",
     "desc": "Boore (2003) point-source: ensemble-mean FAS matches the target FAS within 5 SE from 0.1 to 20 Hz, n stated",
     "test": "tests/verification/stochastic/test_boore_fas.py",
     "reference_keys": [
      "boore2003_smsim",
      "boore_joyner1997"
     ]
    },
    {
     "id": "P08-C02",
     "desc": "RVT peak estimates versus time-domain ensemble medians reported per period as a diagnostic (gates.md rule 5)",
     "test": "tests/validation/stochastic/test_rvt_vs_td.py",
     "reference_keys": [
      "boore2003_smsim",
      "cartwright_lh1956"
     ]
    },
    {
     "id": "P08-C03",
     "desc": "Rezaeian-Der Kiureghian realizations reproduce prescribed Arias intensity, D5-95, mid-time and frequency evolution within 5 SE",
     "test": "tests/verification/stochastic/test_rdk_moments.py",
     "reference_keys": [
      "rezaeian_adk2008"
     ]
    },
    {
     "id": "P08-C04",
     "desc": "RDK predictive equations reproduce the paper's regressions",
     "test": "tests/validation/stochastic/test_rdk_predictive.py",
     "reference_keys": [
      "rezaeian_adk2010"
     ]
    },
    {
     "id": "P08-C05",
     "desc": "Ensemble median Sa versus NGA-West2 median for matched scenarios reported per period as a diagnostic, with no parameter tuning (gates.md rule 5)",
     "test": "tests/validation/stochastic/test_bias_vs_gmm.py",
     "reference_keys": [
      "boore2003_smsim",
      "bssa14"
     ]
    },
    {
     "id": "P08-C06",
     "desc": "Regenerating any record from (config_hash, key) is bitwise identical; every output is SYNTHETIC_STOCHASTIC",
     "test": "tests/invariants/test_generated_invariants.py -k \"seed_reproducibility and stochastic\""
    },
    {
     "id": "P08-C07",
     "desc": "Batch generator: chunked HDF5, resumable after interruption, peak RSS under the configured ceiling (measured)",
     "test": "tests/perf/test_batch_generator.py"
    },
    {
     "id": "P08-C08",
     "desc": "Gradients of ensemble-mean IMs with respect to stress parameter and kappa pass Taylor tests at fixed keys",
     "test": "tests/ad/test_stochastic_ad.py"
    },
    {
     "id": "P08-C09",
     "desc": "Large-ensemble FAS and Sa statistics at n = 10^5 confirm the CPU-scale results",
     "test": "tests/verification/stochastic/test_large_ensemble.py",
     "env": "gpu"
    }
   ]
  },
  {
   "id": "09",
   "title": "Epistemic UQ and differentiable hazard workflows",
   "depends_on": [
    "05",
    "08"
   ],
   "criteria": [
    {
     "id": "P09-C01",
     "desc": "Monte Carlo logic-tree sampling converges to the enumerated mean hazard within 5 SE",
     "test": "tests/verification/uq/test_logic_tree_mc.py"
    },
    {
     "id": "P09-C02",
     "desc": "Fractile hazard curves exact on small enumerated trees",
     "test": "tests/unit/uq/test_fractiles.py"
    },
    {
     "id": "P09-C03",
     "desc": "Laplace calibration of a source parameter from synthetic hazard data: 90% credible-interval coverage within 5 binomial SE of nominal over >= 200 replicates",
     "test": "tests/validation/uq/test_calibration_coverage.py"
    },
    {
     "id": "P09-C04",
     "desc": "Gradient sensitivity maps agree with central finite differences at the Taylor-test rate",
     "test": "tests/ad/test_sensitivity.py"
    }
   ]
  },
  {
   "id": "10",
   "title": "Contracts, interop and CLI",
   "depends_on": [
    "07",
    "08"
   ],
   "criteria": [
    {
     "id": "P10-C01",
     "desc": "Versioned pydantic schemas for every contract type round-trip through JSON schema and HDF5",
     "test": "tests/unit/contracts"
    },
    {
     "id": "P10-C02",
     "desc": "Older schema versions load through migrations; unknown versions raise",
     "test": "tests/unit/contracts/test_versioning.py"
    },
    {
     "id": "P10-C03",
     "desc": "SW4 and SPECFEM station-output readers produce SYNTHETIC_PHYSICS motions on format fixtures",
     "test": "tests/unit/physics"
    },
    {
     "id": "P10-C04",
     "desc": "eqhazard CLI commands run end to end on toy inputs and write contract-valid outputs",
     "test": "tests/unit/test_cli.py"
    },
    {
     "id": "P10-C05",
     "desc": "Frozen downstream fixtures for eq-core, eq-infer and eq-bench load and validate",
     "test": "tests/regression/test_contract_fixtures.py"
    }
   ]
  },
  {
   "id": "11",
   "title": "Benchmark harness, docs and distribution",
   "depends_on": [
    "09",
    "10"
   ],
   "criteria": [
    {
     "id": "P11-C01",
     "desc": "Benchmark runner writes provenance JSON with sha, lock hash, versions, seed, config hash, registry sha256 and timings",
     "test": "tests/perf/test_benchmark_harness.py"
    },
    {
     "id": "P11-C02",
     "desc": "Wheel builds; unit tier passes against the installed wheel in a clean environment",
     "test": "tests/harness/test_wheel.py"
    },
    {
     "id": "P11-C03",
     "desc": "Book notebooks execute on CPU and docs build with -W",
     "test": "tests/harness/test_docs_build.py"
    },
    {
     "id": "P11-C04",
     "desc": "README gallery figures are regenerated from eq-hazard output and every caption states provenance",
     "test": "tests/harness/test_figures.py"
    }
   ]
  }
 ]
}
````

# Appendix F. Method inventory per phase (what to implement)

| Phase | Implement |
|---|---|
| 01 | `Motion` pytree with static metadata and mask; `Provenance` enum and `combine` rules; readers for PEER AT2, COSMOS V1/V2 (and the CESMD-distributed variants), two-column text, miniSEED (optional extra); HDF5 writer/reader with every metadata field; polynomial baseline correction; anti-aliased resampling (windowed-sinc or FFT with documented filter); rotation of horizontal pairs; tapering and windowing; Butterworth bandpass as a scan-based IIR filter with zero-phase option |
| 02 | Exact piecewise-linear SDOF recurrence (Nigam and Jennings 1969) as a `lax.scan` over time for a vector of periods and damping ratios, NumPy reference implementation of the same recurrence, Newmark average-acceleration for comparison; PSA, SD, PSV, SA; RotD50, RotD100 (Boore 2010), GMRotI50 optional; PGA, PGV, PGD with documented integration and baseline handling; Arias intensity (Arias 1970); significant durations D5-75 and D5-95 (Trifunac and Brady 1975); CAV; Sa_avg over a period range; Fourier amplitude spectrum with documented normalization and Konno-Ohmachi smoothing |
| 03 | NGA-West2 ASK14, BSSA14, CB14, CY14, I14 implemented term by term from the papers; coefficient tables via `reference()`; z1.0 and z2.5 defaults from each paper's own relations; hanging-wall terms; aleatory variability models (tau, phi, magnitude dependence); Baker and Jayaram (2008) correlation; GMM logic tree; unknown-input estimation (Kaklamanos et al. 2011) |
| 04 | Planar rupture geometry from strike, dip, rake, Ztor, width, length; Rrup, Rjb, Rx, Ry0 (closed form for planar rectangles); magnitude scaling relations (Wells and Coppersmith 1994; Leonard 2010); truncated Gutenberg-Richter and Youngs-Coppersmith (1985) characteristic MFDs with moment-rate balancing; point, area (discretized) and planar fault sources with rupture floating |
| 05 | Hazard integral over sources, magnitudes, ruptures and epsilon with optional truncation; hazard curves; Poisson conversion; UHS by log-log interpolation; deaggregation in (M, R, epsilon); logic trees over GMMs and source parameters with mean and fractile curves; differentiable hazard (gradients with respect to source, GMM and site parameters) |
| 06 | Conditional Mean Spectrum (Baker 2011); conditional spectrum with variability; exact CS over multiple causal scenarios and GMMs (Lin, Wang and Baker 2013); multivariate normal sampling of ln Sa vectors; code-based design spectrum from user-supplied parameters |
| 07 | Amplitude scaling at T*; least-squares scaling over a period range; greedy mean-and-variance matching selection (Jayaram, Lin and Baker 2011); computationally efficient selection (Baker and Lee 2018); constraints; NGA-West2 flatfile and record loader for user-supplied data |
| 08 | Stochastic point-source method (Boore 2003): omega-squared source with stress parameter, geometric spreading, frequency-dependent Q, kappa, site amplification input, duration model, windowed Gaussian noise; random vibration theory peak estimation (Cartwright and Longuet-Higgins 1956 peak factor, as used by Boore 2003); Rezaeian and Der Kiureghian (2010) site-based fully nonstationary model with predictive equations; batch generator with chunked HDF5, resumption, memory ceiling and config hashing |
| 09 | Monte Carlo logic-tree sampling; exact fractiles for small trees; Laplace approximation for source-parameter calibration from hazard or IM data; gradient-based sensitivity maps; coverage testing of credible intervals |
| 10 | Versioned pydantic schemas mirroring the eqx data classes; JSON-schema export; HDF5 layout; schema migration; frozen downstream fixtures for eq-core, eq-infer and eq-bench; SW4 and SPECFEM station-output readers producing `SYNTHETIC_PHYSICS` motions; `eqhazard` CLI (`hazard`, `deagg`, `target`, `select`, `simulate`, `im`, `convert`, `validate-contract`) |
| 11 | Benchmark runner with provenance JSON; wheel build and clean-environment test; MyST-NB book; README gallery generated from solver output; GitHub Pages docs |

# Appendix G. Reference registry seed (all UNVERIFIED in Phase 0)

Seed `src/eqhazard/references/registry.toml` with these keys: `value = nan`, `band = nan`, `status = "UNVERIFIED"`, `source` and `locator` as given below, empty `quote`. The provenance-auditor fills them in and corrects any locator detail below that disagrees with the primary source (the citations are where to look, not verified facts). Values recalled from memory are never entered.

| Key | Source | Locator |
|---|---|---|
| standard_gravity | CGPM 1901 declaration on standard acceleration of gravity (BIPM SI Brochure) | defined value of g_n |
| nigam_jennings1969 | Nigam and Jennings, Bull. Seismol. Soc. Am. 59(2), 1969 | exact piecewise-linear recurrence coefficients (derive and check, rule 1) |
| newmark1959 | Newmark, J. Eng. Mech. Div. ASCE 85(EM3), 1959 | average-acceleration method (derive and check) |
| boore2010_rotd | Boore, Bull. Seismol. Soc. Am. 100(4), 2010 | RotD50 and RotD100 definitions |
| arias1970 | Arias, in Seismic Design for Nuclear Power Plants, MIT Press, 1970 | Arias intensity definition |
| trifunac_brady1975 | Trifunac and Brady, Bull. Seismol. Soc. Am. 65(3), 1975 | significant duration definition |
| konno_ohmachi1998 | Konno and Ohmachi, Bull. Seismol. Soc. Am. 88(1), 1998 | smoothing window |
| ask14 | Abrahamson, Silva and Kamai, Earthquake Spectra 30(3), 2014, and its PEER report and electronic supplement | median and sigma equations; coefficient table (CSV) |
| bssa14 | Boore, Stewart, Seyhan and Atkinson, Earthquake Spectra 30(3), 2014, and its PEER report and electronic supplement | same |
| cb14 | Campbell and Bozorgnia, Earthquake Spectra 30(3), 2014, and its PEER report and electronic supplement | same |
| cy14 | Chiou and Youngs, Earthquake Spectra 30(3), 2014, and its PEER report and electronic supplement | same |
| i14 | Idriss, Earthquake Spectra 30(3), 2014, and its PEER report | same |
| ngaw2_developer_checks | Check values published by the NGA-West2 developers (PEER NGA-West2 GMPE spreadsheet or report appendices) | per-model check tables (CSV) |
| baker_jayaram2008 | Baker and Jayaram, Earthquake Spectra 24(1), 2008 | correlation equations (derive and check) |
| kaklamanos2011 | Kaklamanos, Baise and Boore, Earthquake Spectra 27(4), 2011 | unknown-input estimation equations and distance conventions |
| wells_coppersmith1994 | Wells and Coppersmith, Bull. Seismol. Soc. Am. 84(4), 1994 | regression tables (CSV) |
| leonard2010 | Leonard, Bull. Seismol. Soc. Am. 100(5A), 2010 | scaling relations (CSV) |
| youngs_coppersmith1985 | Youngs and Coppersmith, Bull. Seismol. Soc. Am. 75(4), 1985 | characteristic MFD (derive and check) |
| hanks_kanamori1979 | Hanks and Kanamori, J. Geophys. Res. 84(B5), 1979 | moment magnitude definition (derive and check) |
| cornell1968_closed_form | Cornell, Bull. Seismol. Soc. Am. 58(5), 1968 | closed-form hazard for the single-source lognormal case (derive and check) |
| thomas2010_peer_psha | Thomas, Wong and Abrahamson, PEER Report 2010/106 | Set 1 and Set 2 case definitions and expected results (CSV, split into sub-keys per case) |
| hale2018_peer_psha | Hale, Abrahamson and Bozorgnia, PEER report on PSHA code verification (2018) | updated case set and results (CSV, sub-keys) |
| baker2011_cms | Baker, J. Struct. Eng. 137(3), 2011 | worked CMS example inputs and outputs |
| lin2013_exact_cs | Lin, Wang and Baker, Earthquake Spectra 29(1), 2013 | exact CS equations (derive and check) |
| jayaram2011_selection | Jayaram, Lin and Baker, Earthquake Spectra 27(3), 2011 | greedy algorithm and reported matching statistics |
| baker_lee2018 | Baker and Lee, J. Earthquake Eng. 22(sup1), 2018 | algorithm and reported statistics |
| asce7_22_ch11 | ASCE/SEI 7-22, Chapter 11 | design response spectrum shape |
| boore2003_smsim | Boore, Pure Appl. Geophys. 160, 2003 | stochastic method equations; example parameter sets |
| boore_joyner1997 | Boore and Joyner, Bull. Seismol. Soc. Am. 87(2), 1997 | generic rock site amplification (CSV) |
| cartwright_lh1956 | Cartwright and Longuet-Higgins, Proc. R. Soc. Lond. A 237, 1956 | peak-factor expressions (derive and check) |
| rezaeian_adk2010 | Rezaeian and Der Kiureghian, Earthquake Eng. Struct. Dyn. 39(10), 2010 | model equations and predictive regressions (CSV) |
| rezaeian_adk2008 | Rezaeian and Der Kiureghian, Earthquake Eng. Struct. Dyn. 37(13), 2008 | model definition (derive and check) |

Where a value can be derived analytically (SDOF recurrence coefficients, closed-form hazard, correlation formulas, peak factors, moment magnitude), the test computes it from the formula and the registry records the derivation and the source equation number, not a number (gates.md rule 1). `asce7_22_ch11` is paywalled; expect it to stay UNVERIFIED unless the human supplies the standard.

# Appendix H. CI, GPU queue, oracle, documentation, reproducibility, README

- `.github/workflows/fast.yml`: copy cfdlab's, with the eq-hazard fast-tier selector, `scripts/license_gate.py` after the guard, and the same `reference-blocked` job.
- `nightly.yml`: copy cfdlab's; the CPU job runs `-m "not gpu and not oracle and not licensed_data"`. Add an `oracle` job on `ubuntu-latest` with Docker that runs `-m oracle` (allowed to fail only when the OpenQuake image digest cannot be pulled, logged).
- `docs.yml`: copy cfdlab's; publishes to `https://phylas-integrity.github.io/eq-hazard/`.
- GPU queue: same format as cfdlab (`scripts/vast/queue.txt`, `run_queue.sh`, `gate.py --ingest NN results.json`). Use it for large stochastic ensembles and coverage studies that exceed CPU budgets.
- Pinning: commit `uv.lock`; JAX stack pinned to cfdlab's versions so both repos can share an environment; upgrades in a dedicated commit in both repos. OpenQuake Docker image pinned by digest.
- Provenance JSON per benchmark run: git SHA and dirty flag, `uv.lock` sha256, package versions, backend and device, x64 flag, seed and config hash, registry keys and their sha256, compile and run times.
- Theory pages: one per method family in `docs/theory/` (records and processing, intensity measures, GMMs, sources, PSHA, target spectra, selection, stochastic simulation, differentiable hazard), with equations, assumptions, validity ranges, AD modes, limitations and references with DOIs.
- Book (`docs/book/`), MyST-NB notebooks in cfdlab's structure: getting_started, motions_and_ims, gmms, sources_and_psha, targets_and_selection, stochastic, differentiable_hazard, verification. Each notebook runs on CPU in under 2 minutes.
- README: same structure as cfdlab's README (title line, badges for Python, fast, Docs, JAX, research-code status, Apache-2.0, ruff; docs link; architecture SVG; gallery; installation; precision; package layout table; verification method; status table from `gate.py --status`; repository map; license). Gallery images are output of eq-hazard runs only, regenerated by `scripts/figures/make_readme.py`, and each caption states provenance (for example "synthetic stochastic suite, Boore 2003 parameters from registry key ..."). Suggested figures: SDOF response-spectrum verification against closed form; NGA-West2 medians by distance with sigma bands; hazard curves with logic-tree fractiles at a toy site; deaggregation bar chart; CMS and CS with a selected suite; stochastic record with its target FAS; differentiable hazard sensitivity map.

# Definition of done

- Module: every public function has a unit test, and the tier tests listed in the design doc pass; ruff, pyright, guard and license gate are clean; docstrings carry equations with numbers and DOIs; declared AD modes are tested and undeclared ones raise; provenance behaviour is tested; the commit message states its evidence.
- Phase: all CPU criteria pass through `gate.py --check`; the verifier verdict PASS is recorded, the phase is marked and tagged `gate-NN`; the PROGRESS.md entry gives absolute magnitudes; gpu, oracle and licensed_data criteria are queued with their inputs stated.
- Project: every phase is PASS, or blocked with evidence; no passing test depends on an UNVERIFIED reference; no coefficient exists outside `references/data/`; no synthetic motion is described as measured anywhere in code, docs or README; docs build with `-W` with executed notebooks and a theory page per family; nightly is green; the unit tier passes against the installed wheel in a clean environment.

END PROMPT
