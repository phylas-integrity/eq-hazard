# Harness import record

Imported from `phylas-integrity/cfdlab` at commit `0284b8e5b74661884684eac0eb8ec644f40fb418` (fetched with `git fetch --depth 1`; the pinned commit was fetchable, so no fallback to main).
The sha256 column is the hash of the adapted eq-hazard file (raw bytes) at the end of Phase 0.
Substitutions applied (A0): `src/cfdlab/` to `src/eqhazard/`, `cfdlab.`/`import cfdlab`/`"cfdlab"` to `eqhazard`, `CFDLAB_` to `EQHAZARD_`,
`openfoam` to `oracle`, remaining `cfdlab` to `eqhazard`; then the hand edits listed below.

| destination | cfdlab source | source SHA | sha256 |
|---|---|---|---|
| `scripts/gate.py` | `scripts/gate.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `d959f668f5d53395eaafe76f7fe61746e06567c5db4f016717532bd2f2df521b` |
| `scripts/guard_tests.py` | `scripts/guard_tests.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `b92c0eb091b8b61105066f5cf47686df35466f981f544deb3df2ca8c4da90a63` |
| `scripts/regen_golden.py` | `scripts/regen_golden.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `3cda5341edd15dc78e17b1b21aec133720f857fe545ec42b70e7931a97a9c0d9` |
| `scripts/vast/run_queue.sh` | `scripts/vast/run_queue.sh` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `f84166f6f9040f4df06b65945fac10a465fb0add803cdaaa7237c34a3e0f02fa` |
| `src/eqhazard/testing/tolerances.py` | `src/cfdlab/testing/tolerances.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `fa0c7fea6b8ba36f71254f538219ac0034d14a48a49db7c757a9ee1461856366` |
| `src/eqhazard/testing/provenance.py` | `src/cfdlab/testing/provenance.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `19dd8b2a21d9b9f17a00850ab4d8a0b45a252fbe2628832427fd1a44393db8ff` |
| `src/eqhazard/testing/jaxprs.py` | `src/cfdlab/testing/jaxprs.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `926cfcc0fe20e3ee9b136fe523f514eded454050a449b0541d27810b0cf96f8d` |
| `tests/conftest.py` | `tests/conftest.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `137c0e46e561b2b2d4fe8fedce34274e480abedc028ce1432d6c0b69b78753fe` |
| `tests/harness/_bash.py` | `tests/harness/_bash.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `57af1e14cd8b8bdcdcd42516ce94b72a31dab124aa55938050e14848bc4aee6f` |
| `tests/harness/test_gate_script.py` | `tests/harness/test_gate_script.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `fbda71fd0ede3a8e6990504b12f3003a7cb2a5d472ac853069e387a624bd0995` |
| `tests/harness/test_guard_selftest.py` | `tests/harness/test_guard_selftest.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `2b189aeaae97b9446ee8582a5b55eaec3adb4c012016d89e1758b1c25e3c7a2b` |
| `tests/harness/test_hooks.py` | `tests/harness/test_hooks.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `cf0bac30f22f7e78e8707102b55b2d60a52d794c768a0a480afd9d76eea3af95` |
| `tests/harness/test_init.py` | `tests/harness/test_init.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `bfd952d01676419ea623af847f8212017410f03a44734ce6f9a8b3281e2118b4` |
| `tests/harness/test_jaxtyping_hook.py` | `tests/harness/test_jaxtyping_hook.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `b132753b14880e945efa1c663fae49f1f1462d02ca8d6ad27016d2cccc2c1d3f` |
| `tests/harness/test_provenance.py` | `tests/harness/test_provenance.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `a12fd570b5b0786eaf274af4fa01bcd22fc29339cfd070f8ed05e52aadf5afc7` |
| `tests/harness/test_regen_golden.py` | `tests/harness/test_regen_golden.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `69046af46ed7554a94895e948909fc4a7fed3952edd30eed394c69b734d84813` |
| `tests/harness/test_docs_build.py` | `tests/harness/test_docs_build.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `2e5c0f4aba79d2a0940cb4206aa6afdfefe19f958aa011cba5ebcc5e64622b31` |
| `tests/harness/test_wheel.py` | `tests/harness/test_wheel.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `90c05b2a0e418be6af5fdadcc0d1f2636999fbe76b2d74c2ae73445d5bc03209` |
| `tests/unit/testing/test_tolerances.py` | `tests/unit/testing/test_tolerances.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `9c4611f7c757f2698139c4ba4800750401b4523d30606b179aac0263eefb2493` |
| `tests/unit/testing/test_jaxprs.py` | `tests/unit/testing/test_jaxprs.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `e0c2e3e8458536274534f3266936e8b704a54258d948777f8e58b749ea7da05f` |
| `.pre-commit-config.yaml` | `.pre-commit-config.yaml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `9c0cd4aa4fb924dfdbc0281772bea3482bfc240c892245b3826b26f3e18f253c` |
| `.gitattributes` | `.gitattributes` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `cb7c0f574b2629642474410ddc736787f39be09837213aa2da1c5a433276e15b` |
| `.python-version` | `.python-version` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `a7b9da5e355ce2ea4508cc53756849f44c960d87a38e5a76d0c734d7512c5371` |
| `docs/conf.py` | `docs/conf.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `897ff8ed55909d01530c2d4c2e86f3298c79dd74376f48979e598768033b214d` |
| `docs/dev/PROGRESS_TEMPLATE.md` | `docs/dev/PROGRESS_TEMPLATE.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `1ab44386a7c8f6732a60ddfa3e0e7f1c96edfb6676ec63bb699ade47a3f04eaa` |
| `docs/dev/CODING_STANDARDS.md` | `docs/dev/CODING_STANDARDS.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `a1039d5bc54cc1d507ed57bc776ba93979857f5d25b0653666d04d2113827791` |
| `docs/dev/TESTING_STANDARDS.md` | `docs/dev/TESTING_STANDARDS.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `8e6a20a1be201c0c7f0101c93a7665cc0cebe1ea31d245f0df6d43980530808d` |
| `.github/workflows/fast.yml` | `.github/workflows/fast.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `610c1b40fe57cb766a01ba523820d2551486671fa0d77787cb0cd34cb5dccc13` |
| `.github/workflows/nightly.yml` | `.github/workflows/nightly.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `1f20053c193366128422a92a9fa0b1489e13b797d695a8a51dd1fed1eb2d7f8f` |
| `.github/workflows/docs.yml` | `.github/workflows/docs.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `dbfed5e9d8a4f14f8c2ca2f0852a96b17c99890c44d92467efc65ca6103b85a9` |

## Hand edits to imported files (assumptions fixed in eq-hazard, harness logic unchanged)

Imported scripts `scripts/gate.py`, `scripts/guard_tests.py`, `scripts/regen_golden.py` and
`src/eqhazard/testing/{tolerances,provenance,jaxprs}.py` carry only the mechanical substitutions.

- `tests/harness/test_provenance.py`: `SEED_KEYS` is the 32 eq-hazard registry keys (cfdlab had 26);
  `VERIFIED_KEYS`, `ADDED_KEYS` and `SPLIT_KEYS` start empty (A0 step 5). Seed-test logic unchanged.
- `tests/harness/test_hooks.py`: project name unified to `EqHazard` in the path fixtures (the cfdlab file mixed two
  spellings); `PROTECTED` rebuilt from the A13c list plus the human-owned files in A12; `ALLOWED` is
  `gmm/ask14.py`, `tests/unit/gmm/test_ask14.py`, `PROGRESS.md`, `BLOCKERS.md`.
  `test_protect_tolerances_requires_approval` is replaced by `test_protect_tolerances_always_blocked`
  (tolerances.py, tolerances.md and gates.md are human-owned after Phase 0). Stop cases name the exact failing
  script (guard_tests, license_gate, protect_manifest) so each check is tested separately; new
  `test_stop_blocks_configured_remote`.
- `tests/harness/test_wheel.py`: criterion id P11-C02; subset is core, testing, registry; removed the
  cfdlab-only reference CSV, benchmark runner and `exponax` assertions; asserts `registry.toml` ships in the wheel.
- `tests/harness/test_gate_script.py`: `test_status_on_real_gate_file` reads `phase_gates.seed.json` instead of a
  hard-coded 17 phases and 18 rows (eq-hazard has phases 00 to 11).
- `tests/harness/test_init.py`: expected JAX line uses `jax.__version__` instead of a hard-coded string.
- `tests/harness/test_jaxtyping_hook.py`: uses `IMVector` and a `ToyIM` instead of cfdlab's `LinearSolution`.
- `tests/harness/test_docs_build.py`: criteria P00-C11 and P11-C03; also checks every stub chapter renders.
- `docs/conf.py`: dropped cfdlab's part-number hook, `BOOK_PARTS` and Binder/Colab buttons; flat toctree;
  `nb_execution_mode = "off"`; added `jupyter_execute` and `.jupyter_cache` to `exclude_patterns`.
- `docs/dev/CODING_STANDARDS.md`, `TESTING_STANDARDS.md`: edited per D2 and D3.
- `.github/workflows/*.yml`: eq-hazard fast-tier selector (adds `licensed_data`), license gate and manifest steps,
  nightly oracle job, Pages target `phylas-integrity.github.io/eq-hazard`.
- `.claude/rules/hazard.md` (not imported, written from A2b): the spec sentence "loaded through
  `reference(key).table()`" is changed to `reference(key).value` because the imported `provenance.py` returns the
  table as the `value` ndarray.
- `scripts/write_table.py` registry fields: uses `data` and `sha256` (what the imported `provenance.py` reads), not
  the `table` field named in C10.

## Other recorded decisions

- Local uv: `uv==0.13.8` is required by `pyproject.toml`; the standalone install at `C:\Users\visha\.local\bin` is used,
  not the anaconda copy (0.6.12).
- The 10 DOIs in `licensing.md` and the theory stubs were checked against Crossref (title and year match the cited
  paper); this verifies bibliographic identity only, not any equation or coefficient.

