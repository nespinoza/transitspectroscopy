# Claude progress log — executing Prompts 0–5 of `Claude_code_report.md`

Branch: `refactor/consolidation` (from `dev-codex-upgrades` @ `fd0cc30`).
Test env: `/Users/newen/anaconda3/envs/transitspectroscopy` (Python 3.12.14, jwst 3.0.0) until Prompt 1 rebuilds it on 3.13.
Baseline: **157 passed, 13 skipped, 2 warnings** (`python -m pytest tests -q`).

**How to resume:** read this file top to bottom; the last unchecked item under the
current prompt is where to continue. Every commit is listed with its hash.

Decisions taken where the report left a choice open (edit if you disagree):
- Version `0.5.0.dev0`.
- Docs tool: Sphinx + myst-nb (astropy ecosystem), hosted on Read the Docs.
- Large files: only `validation/references/soss/jwst_niriss_bkg_0033.fits` (103 MB) exceeds 5 MB; it is already git-ignored and is NOT committed.

---

## Prompt 0 — Secure the work and clean the repository

- [x] Branch `refactor/consolidation` created.
- [x] Commit untracked source/tests/validation scripts — `dac707d`.
- [x] Remove build artefacts (root `CCF.cpython-311-darwin.so`, `build/`, egg-info, swap files, caches, empty `ts_outputs/`); `.gitignore` extended.
- [x] Version `0.5.0.dev0`; CHANGELOG `[0.5.0] - Unreleased` section (Added/Changed/Fixed).
- [x] CODEX_*.md moved to `docs/dev-notes/`; links in README, tests/README, validation/README updated.
- [x] `residual_correction=False` default, docs updated, new test; one existing test now passes `residual_correction=True` explicitly.
- Commit `f712a91`. Tests: **158 passed, 13 skipped** (157 + 1 new test).

**Prompt 0 DONE.**

---

## Prompt 1 — Packaging (pyproject, Python ≥3.13, jwst required), env, CI, README install

- [x] jwst 3.0.0 metadata: `Requires-Python: >=3.11,<3.15` → package declares `>=3.13,<3.15`.
- [x] 3.13 availability (conda-forge osx-arm64 + linux-64, PyPI): numpy 2.2.6, scipy 1.17.1, celerite 0.4.3, george 0.4.4, h5py, pandas all have py313 builds; pymultinest, dynesty, matplotlib, jdcal are noarch; multinest/gsl have no Python dependency; jwst 3.0.0 / ray 2.58.0 ship cp313 wheels; astropy 7.2.2 ships an abi3 wheel; stdatamodels/crds/juliet/astroquery are pure Python. **No pin needs to change.**
- [x] `pyproject.toml` holds all metadata; `setup.cfg` removed; `setup.py` reduced to the optional CCF extension (setuptools cannot call `numpy.get_include()` from pyproject alone). `upgrade.sh` uses `python -m build`.
- [~] `environment.yml` → `python=3.13`, `setuptools>=77`. Building it as a NEW env `transitspectroscopy-py313` so the working 3.12 env is not destroyed (log: scratchpad `env313.log`). Once verified, you can remove the old env and rename: `conda env remove -n transitspectroscopy && conda rename -n transitspectroscopy-py313 transitspectroscopy`.
- [x] `.github/workflows/tests.yml`: `unit` job (pip `.[test]`, ubuntu+macos, py3.13; py3.14 non-blocking) and `full` job (environment.yml via setup-miniconda). Markers `crds`/`network` registered in pyproject; CI runs `-m "not crds and not network"`. (Current tests already avoid CRDS by using local synthetic references.)
- [x] README install section shortened; full details in `docs/installation.md`.
- [x] Verified: `pip install` on Python 3.12 is refused (`requires a different Python: 3.12.14 not in '<3.15,>=3.13'`).
- Commit `83fd01e`.
- [x] New conda env `transitspectroscopy-py313` (Python 3.13.16, jwst 3.0.0): `pip install --no-build-isolation --no-deps .` OK, `pip check` clean, CCF built for cp313. Full suite: **158 passed, 13 skipped** (3rd warning is upstream photutils deprecation inside jwst).
- [x] Fresh venv on 3.13 with plain `pip install ".[test]"`: pulls jwst 3.0.0, imports, **156 passed, 15 skipped** (2 extra skips need juliet/ray/C extras not in `[test]`).
- [x] yamllint on the workflow: clean.
- The docs toolchain (sphinx 9.1, myst-nb 1.4, pydata-sphinx-theme 0.23, numpydoc, sphinx-copybutton) and seaborn were pip-installed into `transitspectroscopy-py313`.

**Prompt 1 DONE.**

---

## Prompt 2 — Docs, README, tutorials

- [x] Moved `validation/{README,SOSS_README,MIRI_README}.md` and all `*_REPORT.md` to `docs/validation/` (renamed: nirspec-nrs1, soss, miri, soss-report, soss-optimal-report, soss-overlap-report, miri-report, miri-ramp-comparison-report, gp-sweep-report); `SHARED_PROFILE.md`/`RAMP_FITTING.md` → `docs/guides/`. Links rewritten: cross-doc links relative, repo files → GitHub `blob/master` URLs, git-ignored `validation/runs/...` products → plain code paths. New short `validation/README.md` index of scripts/configs.
- [x] Sphinx docs (myst-nb, pydata theme, mermaid): index, installation, quickstart, concepts, guides (nirspec, optimal-extraction, shared-profile, soss, miri, ramp-fitting, lightcurve-fitting), tutorials, API (autodoc), validation index with headline table, changelog (includes CHANGELOG.md). `docs/dev-notes/` excluded from the build.
- [x] README ≈ 290 words (author voice + citation kept).
- [x] Synthetic tutorials executed at build (each ~3 s): `optimal-extraction` (shows box vs polynomial vs GP; also shows that 3 polynomial terms are biased (pull std 7.2) where 6 terms are fine (1.05) on a bright spectrum — a real property of the Marsh polynomial model, not a bug), `shared-profile` (recovers 1.007 ± 0.022 % vs injected 1 %), `ramp-fitting` (pull std 0.995). Real-data `realdata-soss-hatp14b`, `realdata-miri-ltt1445a` (not executed).
- [x] Original 4 notebooks: static check — every `ts.*` call exists and accepts its keywords (0 problems). Fixed Python 3.12+ invalid-escape `SyntaxWarning`s (6 LaTeX label strings → raw strings). Not changed: a label in WhiteLightFitting says NRS1 while plotting `rms_nrs2` (author's content).
- [x] `.readthedocs.yaml` (py3.13, fail_on_warning); docs CI job. `sphinx -W` build: **succeeded, 0 warnings**. Docstring markup fixes only (no code changes) in jwst.py/spectroscopy.py/utils.py; CHANGELOG versions are now `##` headings.
- Commits `6609e55`, `cfe4db3`. (Note: commit `83fd01e` accidentally included a temporary `condaenv.*.requirements.txt` written by conda; removed in `6609e55`.)
- [x] Smoke run of the Quicklook flow (load → detector_calibration → fit_ramps → stage2, 2-pixel box) on the single local NRS1 segment with Python 3.13 / jwst 3.0.0 / CRDS_PATH=/Users/newen/crds_cache: **passed** — 391 integrations, white-light RMS of first 100 integrations 252.7 ppm (undetrended), 671 s. White-light curve kept as `equiv/smoke_whitelight_before.npy` to re-check after the refactor. Full re-execution of the four original notebooks needs the full PID 1118 (NRS1+NRS2, all segments) and PID 1177 downloads, which I did not do.
- Env note: set `CRDS_PATH=/Users/newen/crds_cache` on `transitspectroscopy-py313` (the old env had no CRDS_PATH; validation runs recorded that path). Registered the env's own `python3` Jupyter kernel (`ipykernel install --sys-prefix`), since base Anaconda's kernel was shadowing it.
- Note: `jwst` is still imported lazily inside the package (allowed by the prompt; keeps `import transitspectroscopy` fast and the existing "blocked optional imports" test valid).

**Prompt 2 DONE** (pending only the background NRS1 smoke run result, see above).

---

## Prompt 3 — `transitspectroscopy.core` (no jwst/stdatamodels/gwcs imports)

Equivalence baseline: scratchpad `equiv/record.py` records 956 arrays from every function
being moved (Marsh poly/GP, box, simple, tracing/CCF, utils binning, outlier detector,
all detector algorithms incl. side refpix / group 1/f / TSO jump on fake models, ramp
fitting, shared profiles incl. hyperparameter fit, SOSS helpers/optimal/overlap,
photometry incl. GP PSF). `equiv/before.npz` recorded at commit `cfe4db3`; verified
deterministic (two runs identical). After refactor: rerun and `compare.py before after`.

Layout decision (deviation from the report's suggested file list, for readability):
`core/profiles.py` holds the Marsh profile fit and the profile bases; `SharedProfile`
lives in `core/shared_profile.py`, and joint multi-trace (overlap) fitting in
`core/overlap.py`, rather than one ~1,200-line `profiles.py`.

- [x] core/kernels.py — one covariance (Matérn 3/2, 5/2, squared-exponential) + `inducing_cholesky` + `whitened_basis`, used by Marsh GP profiles, SharedProfile and the 2-D GP PSF (NumPy and SciPy Cholesky verified bitwise equal before unifying on SciPy).
- [x] core/geometry.py (legacy Marsh geometry + native-pixel windows + `aperture_weights`), core/profiles.py (`power_basis`, `legendre_basis`, `gp_basis`, `marsh_gp_options`, `fit_marsh_profile`), core/extraction.py (`box_spectrum` = your getSimpleSpectrum algorithm, `fractional_box`, `marsh_box`, `marsh_optimal`, `frozen_profile`, `solve_blended`).
- [x] core/shared_profile.py (SharedProfile, fit_shared_profile, public `fit_coefficients`, `pixel_profile`, `profile_basis`, `MODEL_VERSION`), core/overlap.py (`JointProfileFit`, `train_joint`, `extract_blended`, `unmodeled_pixels`).
- [x] core/tracing.py (your trace_spectrum/CCF/FWHM functions + SOSS `refine_trace`, `trace_motion`), core/ccf.py (was `_ccf.py`), core/backends.py (`select_backend`), core/photometry.py (`_precision` → public `sky_precision`), core/ramps.py (`_weights` → `difference_weights`).
- [x] core/detector.py: your array functions moved unchanged (cc_uniluminated_outliers, get_roeba, get_loom, get_last_minus_first, spill_filter, get_uniluminated_mask, correct_1f) + new kernels `subtract_side_pedestal`, `group_1f_correct`, `tso_jump_flags`. `jwst.side_refpix_correction` / `group_1f_correction` / `tso_jumpstep` keep their signatures and become thin datamodel wrappers.
- [x] core/timeseries.py (`outlier_detector`, `mad_sigma`), core/binning.py (`bin_at_resolution`), core/provenance.py (`file_sha256`, `option_record`); `src/jwst_models.py` (`open_model`, `integration_times`) replaces the private `soss._model/_times` that miri imported.
- [x] Shims: spectroscopy.py (1,159 → 485 lines; getP/getOptimalSpectrum/getFastSimpleSpectrum/getSimpleSpectrum keep signatures and C dispatch; tracing names re-exported), shared_profile.py, photometry.py, soss_overlap.py, timeseries.py, ramp_fitting.py (JWST layer only), utils.py (re-exports bin_at_resolution, get_mad_sigma). Deleted `_optimal_extraction.py` (Codex-internal, never released). `reduce_soss` source-hash list updated to the new file locations (Prompt 5 replaces that mechanism).
- [x] All moved Codex code formatted with `ruff format` (AST-preserving; quote style preserved; ≤100 columns, no semicolons); `[tool.ruff]` added to pyproject. Your moved functions keep their logic and comments.
- [x] Tests: legacy-API test now uses `inspect` on the imported objects (same contract: names, order, defaults, **kwargs) instead of parsing source files; tests that used private helpers now use the public core names. New `tests/test_core_layering.py`: core imports no jwst/stdatamodels/gwcs (checked in a subprocess and on the source), and no module imports another module's underscore names.
- [x] **Equivalence: 956 arrays, 955 bit-for-bit identical; 1 (cached GP PSF evaluator grid) differs at 3e-16 relative** (Cholesky now via SciPy) — within rtol=1e-12.
- [x] Suite: **161 passed, 13 skipped** (158 + 3 layering tests). `sphinx -W`: succeeded (API page now documents core).
- [x] Post-refactor NRS1 smoke run (real data, full load → stage2 flow): white-light curve **bit-for-bit identical** to the pre-refactor run.
- Commits `396b01d`, `425bb38` (gp_sweep: uses core geometry; warns instead of refusing on changed sources).

**Prompt 3 DONE.**

---

## Prompt 4 — Mode registry, ExtractionConfig, SOSS/MIRI in the main flow

Decisions (the report's decision lines were removed; I used its recommendations):
- Detector stage for every mode = `ts.jwst.load(...).detector_calibration()` with the
  author's custom steps chosen by the Mode (as before); the official calwebb_detector1
  remains available through `miri.extract_photometry(input_product='uncal')` / `stage1`.
- SOSS: the JWST background step (zodiacal light, CRDS bkg template) runs on a median
  rate image after ramp fitting and before tracing/extraction (unchanged algorithm,
  now recorded as the mode's `background_strategy='jwst_background_step'`). Tracing is
  still PASTASOSS + the double-Gaussian refinement (I did not switch it to the CCF
  tracer: that would change validated SOSS results; noted as a follow-up).
- Mode names are unchanged (`nirspec/prism`, ..., `miri/photometry`, alias `miri/imaging`)
  because `load.mode` values are user-visible.

- [x] `src/instruments/` (`modes.py`: Mode, register/unregister, identify, identify_model,
  list_modes, UnknownModeError; `jwst_modes.py`: built-in modes with the historical values).
- [x] jwst.py: all `self.mode == ...` / `mode == ...` branches replaced by Mode lookups
  (check_status, fill_calibration_parameters, detector_calibration, stage1, stage2 tracing
  and extraction defaults, NRS1/NRS2 suffixes). `cds_stage1` (experimental, takes its own
  `instrument` string) left as is.
- [x] `src/config.py`: ExtractionConfig + `from_stage2_arguments` + mode-aware `validate`.
  stage2 gains `config=` and dispatches on `mode.stage2` ('spectral' | 'soss' | 'imaging' |
  callable plug-in). Deprecated keywords: extraction_backend, profile_method, gp_options,
  extraction_options, shared_profile, shared_profile_options, soss_options, miri_options.
  The author's original stage2 arguments do not warn.
- [x] soss.reduce_soss → `extract_soss` (+ deprecated wrapper); miri.reduce_miri →
  `extract_photometry` (+ deprecated wrapper). Callers in tests/validation updated.
- [x] tests/test_instruments.py (11 tests): registry, historical defaults, synthetic
  stage2 for PRISM, G395H NRS1/NRS2, G395M NRS1/NRS2, SOSS & MIRI dispatch equivalence
  (config vs keywords), plug-in mode with no jwst.py edits, config validation.
- Suite: **172 passed, 13 skipped**. Commit `18df404`.
- [x] NRS1 real-data smoke run on Prompt 4 code: white-light curve **bit-for-bit identical** to the pre-refactor run (mode identified through the registry).
- [x] `load.sort_filenames` sorts by (exposure, segment) instead of segment only (same order within one exposure; correct for multi-exposure visits).
- [x] Docs: `docs/guides/adding-a-mode.md`; API pages for config/instruments; SOSS/MIRI guides now lead with load → detector_calibration → fit_ramps → stage2 (commit `c807d31`).
- [x] **SOSS validation re-run** (`validation/runs/soss_prompt4_check`, same command/pinned references as `soss_overlap_20260925_final`): status complete; every non-timing number in reduction.json identical (orders 96, optimal 216, extraction_comparison 207, order_overlap 16, background 9); **all 9 saved spectra files (box/polynomial/GP × orders 1–3) bit-for-bit identical**; order-1 white-light depth 6779.4 ppm as reported.
- [x] **MIRI validation re-run** (`validation/runs/miri_prompt4_check`, full rateints → calwebb_image2 → cutouts → photometry, both visits, 164 s): status complete; cutouts/centroids/sky/flags/times bit-for-bit identical; aperture-sum fluxes bit-for-bit identical; GP fluxes differ by ≤1.1e-15 relative per integration (headline GP RMS 637.976148959680 → 637.976148959682 ppm; max relative change of any reported number 1.9e-11), from the SciPy-vs-NumPy Cholesky unification in Prompt 3. Standard products written to `visit*/products/`.
- Not testable here: the uncal → load → stage2 path for SOSS/MIRI on real data (only rateints are on disk for PIDs 1541/9234); covered by synthetic tests only.

**Prompt 4 DONE.**

---

## Prompt 5 — Products, provenance, runner, validation ports

- [x] `core/products.py`: SpectroscopicTimeSeries, PhotometricTimeSeries, LightCurveSet; FITS (multi-extension, METADATA JSON extension, provenance summary in header) + ECSV I/O; `write_products/read_products`; white-light and wavelength binning; `resolution_edges`.
- [x] `core/provenance.py`: `build_manifest` (package/git commit+dirty/Python/numpy/jwst/crds versions, CRDS context, input names+sizes+SHA-256, resolved config + its SHA-256, seeds, timestamps), `check_manifest` (warn; `strict=True` raises), manifest sidecars `<file>.provenance.json`.
- [x] Every reduction path returns `result['products']` and writes them: spectral stage2 (`pipeline_outputs/products<suffix>/`: `<det>_corrected`, `<det>_original`, `<det>_whitelight`), SOSS (`products/`: `order<N>_<box|polynomial|gp>` + fixed-band `_whitelight`), MIRI (`products/`: `sum`, `gp`). `stage2(mode=..., write_products=...)` added.
- [x] `soss.load_products(strict=False)` warns instead of refusing when source files changed.
- [x] `ts.jwst.download(..., exposure=, segments=, detectors=, skip_existing=True)` returns the selected paths (+ test).
- [x] `src/runner.py` (`ts.run`, `load_config`, step folders `<step>-<hash>`, force/from_step, per-exposure loading, CRDS context pinning, keep_stage2) and `src/cli.py` (`transitspectroscopy run config.toml`, `transitspectroscopy modes`); console script in pyproject.
- [x] Runner tests (`tests/test_runner.py`: products/manifests, step reuse, recompute on change, from_step, TOML + CLI, config errors, warn/strict). Suite **177 passed, 13 skipped**. Commit `c67b9d5`.
- [x] Runner docs: `docs/guides/running.md`; quickstart/README mention `transitspectroscopy run`; API pages for runner/products.
- [x] Validation ports (commit `5d24149`, docs `1fe6ac9`): `validation/configs/{nrs1-hatp14b,soss-hatp14b,miri-ltt1445a}.toml` (MAST via ts.jwst.download, CRDS context pinned for NRS1, pinned SOSS references, [validation] diagnostic settings). `validate.py --config X.toml` (or `--mode`) runs `ts.run` then the diagnostics; soss/miri drivers keep their plots/metrics; drivers use the installed package and refuse a stale install. Old JSONs → `validation/configs/legacy/`. Runner loads data only when needed; download takes exposure lists and treats `.fits.gz` as present. Old `--reuse-*` options replaced by the runner's step caching.
- [~] Re-running the three ported validations (background batch, scratchpad `validations_p5.log`, outputs `validation/runs/{miri,soss,nrs1}_prompt5_runner`), to compare with the reviewed runs.
  - [x] **MIRI (ported, from config alone): reproduces the report** — sum RMS 659.297653/646.667056 ppm, GP RMS 637.976149/632.427043 ppm (visits 1/2), all integrations and segments selected; sum fluxes, times and centroids bit-for-bit identical, GP fluxes ≤1.1e-15 relative (182 s).
  - [x] **SOSS (ported, from config alone): bit-for-bit identical to the reviewed run** — every number in orders/optimal/extraction_comparison/order_overlap/background (544) identical, all 9 spectra files identical; data via ts.jwst.download (MAST query, files reused), rateints through ts.jwst.load → stage2 (13 min, fits in 8.6 GB RAM).
  - [x] **NRS1 (ported, from config alone): reproduces the report.** First attempt was killed (exit 137) because the disk was 98% full and swap could not grow; after I deleted ~16 GB of my own scratchpad smoke outputs and test venv, the rerun (`--from-step calibrate`, 1295 s) completed: white-light RMS **simple 264.1 / polynomial 273.0 / GP 265.6 ppm**, **1537** common columns (2.674–3.717 µm), trace-motion RMS **0.001906** px, FWHM-change RMS **0.0004471** px, median FWHM **1.8017** px, median simple−polynomial difference **0.8294** DN/s — all as reported in docs/validation/nirspec-nrs1.md. (The original reference folder `nrs1_segment001_20260922_final` is no longer on disk, so this is a comparison with the reported numbers, not file-by-file.)
  - Disk note for you: the volume is at ~90% after cleanup; `validation/runs/` holds ~12 GB of runs (mine: `*_prompt4_check`, `*_prompt5_runner`) that you may delete once reviewed.



**Prompt 5 DONE.** Not done: the optional item 5 (embedding SharedProfile/PSF models *inside*
the product FITS). The models are saved next to the products (as before), and shared-profile
fingerprints are recorded in the product metadata.

---

## Final state (Prompts 0–5)

- Branch `refactor/consolidation`, all work committed (not pushed). Suite: **178 passed, 13 skipped** on Python 3.13 / jwst 3.0.0 (`transitspectroscopy-py313` env). Docs: `sphinx -W` clean.
- Real-data checks: NRS1 smoke run bit-identical after Prompts 3 and 4; SOSS bit-identical after Prompt 4 and through the runner; MIRI aperture sums bit-identical and GP ≤1e-15 relative; NRS1 validation reproduces every reported headline number through the runner.
- Things for you to do / decide:
  - Swap the conda env: `conda env remove -n transitspectroscopy && conda rename -n transitspectroscopy-py313 transitspectroscopy` (the new env also has CRDS_PATH set and the docs toolchain installed).
  - Disk is ~90% full: `validation/runs/*_prompt4_check` and `*_prompt5_runner` (~10 GB) can be deleted after review.
  - Not tested on real data: uncal → load → stage2 for SOSS and MIRI (only rateints on disk); the GitHub Actions workflows (only linted locally).
  - SOSS tracing still uses the PASTASOSS + double-Gaussian refinement (switching to your CCF tracer would change validated results).

---

## SOSS uncal validation — PID 1541 obs 1, the 6.1-hour TSO (2026-10-17)

Request: download with transitspectroscopy, run the pipeline from uncal, white-light curve,
RMS about a 100-point median filter.

- Exposure `jw01541001001_04101_00001` (572 ints × 6 groups, SUBSTRIP256, EXPEND−EXPSTART = 6.11 h).
- [x] Downloaded with `ts.jwst.download(1541, 1, outputfolder='validation/data/soss_uncal', data_product='uncal', exposure=...)`: 4 segments, 3.6 GB.
- Memory: this Mac has 8.6 GB RAM; `ts.run` would hold all 4 segments' ramps at once (~16 GB).
  New `validation/soss_uncal_calibrate.py` runs load → detector_calibration → fit_ramps (mode defaults,
  TSO jump window 10) per segment, keeps `stage1/<seg>_rateints.fits`, deletes the GB-sized ramps.
- [x] seg001: 265 s, all steps COMPLETE, CRDS jwst_1584.pmap, peak swap ~7.4 GB.
- [x] seg002–004: 185 / 198 / 194 s. Four rateints in `validation/runs/soss-hatp14b-uncal/stage1/`.
- [x] Stage 2 (`validate.py --config validation/configs/soss-hatp14b-uncal.toml`): complete, 900 s, 572 integrations.
- Result (100-pt median-filter RMS, ppm; table in `validation/runs/soss-hatp14b-uncal/white_light_rms_summary.txt`):
  order 1 box 484.6 (139.5 without integration 60), polynomial 447.1 (130.0), GP 445.2 (132.9);
  archive rateints: 192.3 / 120.2 / 122.8.
- Integration 60 (seg001) is +11,100 ppm: a detector-wide event adds ~300 DN to the first group difference of
  every illuminated pixel. The JWST jump step (archive) flags 32 % of trace pixels (>=2000 DN/group); the TSO
  jump step at nsigma=10 flags 9 %, since 300 DN < 10 sigma of photon noise there. Not fixed (needs a decision).
- Transit fits: order-1 depth 6782 ± 229 ppm (reference 6750 ± 40, 0.14 sigma).
- [ ] Stage 2: `python validation/validate.py --config validation/configs/soss-hatp14b-uncal.toml`
  (same extraction settings as soss-hatp14b.toml; `validate.py` now also resolves `data.glob` against the repo root).
- Reference (archive rateints, soss_prompt5_runner), order-1 white light, 100-pt median-filter RMS:
  box 192.0, polynomial 120.0, GP 122.6 ppm; order 2: 244.7 / 143.8 ppm.

### Why the TSO jump step misses integration 60 (investigation, no code changed)

- The event: in integration 60 (seg001), columns 1024–2047 of the active pixels shift by an additive,
  illumination-independent amount between groups 0 and 1 (group 0 about 200 DN low, groups 1–5 about 115 DN high).
  Only the first group difference changes, by 280–390 DN (smooth along columns, constant along rows).
  The reference rows and columns don't show it, so refpix can't remove it. It is the only such event in the 572 integrations
  (332 DN against a 3 DN scatter in the half-detector difference statistic).
- `tso_jump_flags` tests each pixel separately: |r| > nsigma·σ_pixel, with σ_pixel from the MAD of that pixel's
  group-difference time series. Faint pixels have σ≈11–13 DN (z≈22, 97 % flagged). On the trace σ≈49 DN (photon noise), so z≈6.3:
  only 9 % are flagged at nsigma=10. The unflagged 95 % of the trace flux keeps +309 DN in one of 5 differences,
  which adds 309/(5·5.494 s) = 11.2 DN/s to the rate (11.4 measured), i.e. +1.1 %.
- Lowering nsigma doesn't fix it: at nsigma 7/5/4/3 the flagged fraction of trace pixels is 0.39/0.72/0.86/0.95, but the unflagged
  ones stay biased (274/233/200/157 DN, because of selection).
- Subtracting a per-column offset estimated from low-signal pixels (for that integration and group) removes it:
  on the trace, the median z goes from 6.3 to −0.40 and no pixel exceeds 10σ.
- Proposed change: a common-mode stage in the TSO jump step (detect and correct, or flag, coherent per-column
  offsets per integration and group before the per-pixel test). See the chat answer, 2026-10-17.

### Culprit in our Stage 1: `clean_flicker_noise` is never run (2026-10-17)

- Archive seg001 header: `S_CLNFNS = COMPLETE` (jwst 2.0.1, jwst_1535.pmap); every reference file is the same as ours.
- CRDS `pars-detector1pipeline` for this exposure: `clean_flicker_noise` skip=False, background_method='median_image',
  mask_science_regions=True, n_sigma=0 (and jump rejection_threshold=6). Our `detector_calibration` calls the steps
  one by one with `Step.call`, so pipeline-level CRDS parameters never apply, and `clean_flicker_noise` isn't in the
  mode's step list.
- Test (integrations 40–80 of seg001; our Stage 1, then RampFitStep, sum over trace pixels):
  without it, int 60 = +12,220 ppm and the others' scatter is 182 ppm; with `CleanFlickerNoiseStep` (CRDS parameters)
  before ramp fitting, int 60 = +138 ppm and the others' scatter is 145 ppm.
- Scratch test: `<scratchpad>/cfn_test.log`. No library code changed yet.

### clean_flicker_noise in Stage 1; TSO jump vs STScI jump (2026-10-17, in progress)

Plan:
- [x] Mode registry: SOSS `detector_steps['post_jump_steps'] = ('clean_flicker_noise',)` (other modes: none, so no change).
  `detector_calibration` runs these after the jump step and before ramp fitting, with `Step.call` (CRDS step pars apply).
- [x] TSO jump intermediate ramps saved only when `save=True` (currently always).
- [x] Bug: `use_tso_jump=False` passes `jump_threshold` (not a JumpStep parameter), so the STScI default rejection_threshold=4 is used;
  map it to `rejection_threshold` like `stage1()` does (explicit `rejection_threshold` wins).
- [x] `validation/soss_uncal_calibrate.py --jump {tso,jwst}`, save=False and write only the rateints.
- Code commit `1201ea1` (tests 179 passed). Old no-CFN stage1 rateints deleted.
- Note: the first variant A run used a STALE install (non-editable; no CFN). Discarded. The calibration script now
  refuses a stale install (validate.installed_package). Reinstalled with `pip install --no-build-isolation --no-deps .`.
- [~] Variant A (Stage 1 rerunning, output validation/runs/soss-hatp14b-uncal-tsojump/): TSO jump + CFN → stage1-tsojump → Stage 2 (configs/soss-hatp14b-uncal.toml).
- [ ] Variant B: STScI jump (rejection_threshold=6, the CRDS pipeline value for SOSS) + CFN → stage1-jwstjump → Stage 2
  (configs/soss-hatp14b-uncal-jwstjump.toml).
- Disk: about 10 GB free; each variant's rateints are 6 GB. I'm deleting the old no-CFN stage1 rateints (its Stage 2
  results and RMS table are kept), and A's rateints after A's Stage 2 if needed.
- Variant A rerun: seg001/002 done (505/481 s; with clean_flicker_noise, swap grew ~10 GB and filled the disk). Killed (137)
  in seg003 at 303 MB free. Freed 4.8 GB by deleting the two regenerable NRS1 intermediate ramps in
  `validation/runs/nrs1_prompt5_runner/reduction/calibrate-715b63a75a7c/exposure1/ts_outputs/` (linearitystep, tsojumpstep;
  the results are kept). Resumed seg003–004 with a guard that stops below 1.5 GB free (log stage1_resume.log).
- Resumed run STOPPED by Claude Code (system critically low on memory) during seg003. Not restarted (needs the user's OK).
  Done: variant A seg001 + seg002 rateints (stage1-tsojump/). To do: A seg003–004, A Stage 2, then variant B.
  Resume: `python validation/soss_uncal_calibrate.py validation/data/soss_uncal/*_uncal.fits --output validation/runs/soss-hatp14b-uncal-tsojump/stage1 --jump tso`
  (skips finished segments).
- Partial check (seg001 ints 40–80, trace-pixel sum): int 60 = +142 ppm (TSO jump + CFN), against −177 ppm for the archive;
  scatter of the other integrations 147 ppm (ours) vs 219 ppm (archive). The event is fixed by CFN with the TSO jump.

### One-segment comparison: CFN vs group 1/f, TSO jump vs STScI jump (2026-10-17)

User: just seg001; 4 reductions run serially; white-light RMS plots for each.
Folder `validation/runs/soss-seg1-comparison/<variant>/` (stage1 rateints + Stage 2 via
`validate.py --config validation/configs/soss-hatp14b-uncal.toml --input-glob <stage1 rateints> --output <variant> --skip-transit`).
- [x] 1_cfn_tsojump: Stage 1 reused from the variant A run (current code); seg002 rateints deleted.
- [x] 2_group1f_tsojump: `--group-1f --skip-clean-flicker-noise` (262 s, peak RSS 4.8 GB)
- [x] 3_cfn_jwstjump: `--jump jwst` (rejection_threshold 6) (560 s, 4.4 GB)
- [x] 4_group1f_jwstjump: `--jump jwst --group-1f --skip-clean-flicker-noise` (246 s, 4.7 GB)
- [x] Stage 2 for all 4 (about 560 s each, `--skip-transit`).
- [x] `validation/soss_segment_comparison.py` written and tested (references: archive_rateints = soss_prompt5_runner, uncal_no_correction = soss-hatp14b-uncal; first 144 ints).
  Run: `python validation/soss_segment_comparison.py validation/runs/soss-seg1-comparison --reference archive_rateints=validation/runs/soss_prompt5_runner --reference uncal_no_correction=validation/runs/soss-hatp14b-uncal`
- Results (seg001, 144 integrations; order 1 box/polynomial/GP; tables in validation/runs/soss-seg1-comparison/white_light_rms*.{json,txt}, plots white_light_rms_*.png):
  - All integrations: 1 CFN+TSO 120.4/117.0/119.9; 2 g1f+TSO 213.9/209.6/214.0; 3 CFN+STScI 132.1/123.2/125.8;
    4 g1f+STScI 219.7/210.6/215.4; archive 193.6/123.0/125.6; uncal with neither 934.7/862.6/857.5.
  - Without int 60: 1 120.8/117.1/120.3; 2 122.7/120.6/123.1; 3 132.4/122.5/126.1; 4 132.1/124.6/126.9.
  - Group 1/f overcorrects int 60 (−2,100 ppm). The event offset is constant AFTER linearity (raw offset +320 DN on dark pixels, 306→266 DN
    over the groups on the trace); group_1f runs before linearity and subtracts the dark-pixel raw value from the trace, giving
    −10 DN/group ≈ −1.8 DN/s (measured −1.83). Moving group_1f after linearity should fix it (not tested).
  - The TSO jump step beats the STScI jump step (rejection 6) for the box: order 1 121 vs 132, order 2 144 vs 152 ppm.

## 2026-10-18: group 1/f vs clean_flicker_noise (jwst 3.0.0 source review)
- CFN (SOSS CRDS pars: background_method=median_image, mask_science_regions, n_sigma=0, fit_method=median):
  builds a draft rateints, subtracts the SOSS background (BackgroundStep), box-extracts order 1 for a
  white-light scale, takes the median ramp over integrations, and subtracts `scale_i*median_ramp +
  background_ramp` from every group (group 0 included) before the masked column median; adds it back.
  Mask: pastasoss traces of all orders, +-16 px. Runs on linearized, dark-subtracted ramps after jump.
- group_1f: no scene subtraction; one |LMF|-weighted centroid per column, +-10 px. On PID 1541 seg 1 the
  centroid misses order 1 by 15-45 rows for columns <1800 (pulled by order 2/background); the mask holds
  1-7% of the column flux there (73% only at columns >1900, where order 2 is absent).
- Int-60 offset is compressed by nonlinearity (raw 320 dark vs 266-306 trace): pixel-level, not
  amplifier-level (absent in ref pixels). Genuine 1/f is additive -> pre-linearity is the right place.
- Suggested: scene-subtracted (scaled median ramp) group_1f, multi-order mask, DQ/NaN exclusion,
  vectorization; keep it before linearity; treat outlier column events as pixel-level (correct in
  linearized space, x' = f^-1(f(x) - delta)). Untested; test plan in the chat answer.
- Correction (user meant `core.detector.correct_1f`, Stage 2): the SOSS Stage 2 path (`src/soss.py`) does
  not call correct_1f; with scale_1f=True it subtracts a plain per-column median of background-subtracted
  rates outside a static mask (all orders, aperture_radius+12 px; no scaled template). correct_1f is only
  used by the NIRSpec/legacy Stage 2 (jwst.py ~L2600) and the CDS path (~L1557). correct_1f = rate minus
  white-light-scaled median rate, then median of an annulus r_in<|dy|<r_out around the trace.
- Rate-level vs group-level: JWST ramp fit uses SNR-dependent weights (power 0 dark .. 10 bright), so a
  column offset projects onto the slope differently for trace and background pixels: a groups-1..5 step
  gives 0.143*delta/t_group (uniform) vs 0.20*delta/t_group (end-weighted). Measured int-60 trace excess
  11.2 DN/s matches 0.2*320/5.494 = 11.6 DN/s. For iid per-group 1/f, a rate-level correction from dark
  pixels leaves ~0.15 sigma_g of the ~0.28 sigma_g on the brightest pixels.
- correct_1f edge bug: `signal[:int(y - outer)]` with y < outer gives a negative stop index and masks
  almost the whole column, keeping only far rows.
- int-60 JUMP flags in variant 1 rateints: 31% of bright trace pixels, 0% of dark pixels (cols 1100-2000).

### Stage 2 1/f test on the group 1/f rates (2026-10-18)
User asked to run it. `src/soss.py`: new `onef_method` ('median' default, unchanged; 'template' =
correct_1f-style scaled median-rate template, current mask; 'template_ring' = template + only the
pixels between aperture_radius and aperture_radius+12 of the traces). Helper `soss.column_levels`.
Runs (Stage 2 only, on validation/runs/soss-seg1-comparison/2_group1f_tsojump/stage1 rateints),
folder validation/runs/soss-seg1-stage2-1f/g1f_stage2_{template,template_ring,none}; configs are
the uncal toml with `onef_method` / `scale_1f = false` (scratchpad copies; command:
`validate.py --config <toml> --input-glob <rates> --output <folder> --skip-transit`).
'median' = the existing 2_group1f_tsojump run.
- [x] template, template_ring, none (about 870 s each, peak RSS 1.8 GB); comparison plots/json in the
  folder (`soss_segment_comparison.py ... --reference g1f_stage2_median=... --reference cfn_stage2_median=...`),
  table without int 60 in `white_light_rms_without_int60.txt`.
- Without int 60 (box/poly/GP, ppm): order 1 none 122.1/117.0/118.2, median 123.1/120.8/123.4,
  template 120.1/118.0/120.0, ring 128.5/123.9/126.1, CFN+median 121.0/117.3/120.3.
  Order 2 none 168.0/174.8/174.8, median 143.0/140.6/139.6, template 141.7/136.1/135.7,
  ring 166.7/150.8/151.4, CFN+median 143.5/138.4/137.8.
- Int 60 (order 1 box): none -2115, median -2106, template -2046, ring -2046 ppm: no Stage 2 variant fixes it.
- [x] User: activate the correct_1f-style Stage 2 1/f for SOSS with masks around orders 1, 2 and 3:
  `extract_soss(onef_method='template')` is now the default (masks +-(aperture_radius+12) px around
  each of orders 1-3, plus 4 edge columns). Checked on seg001: all three orders' apertures fully masked
  (orders 1/2/3 cover columns 4-2043/4-1813/4-1141), >=91 unmasked pixels per column (median 133),
  0.9% of the median-rate light unmasked. This changes default SOSS outputs (requested).

### Group-level 1/f with median group-difference templates (2026-10-18)
User: like correct_1f but per group; template for group k = median over integrations of
(group k+1 - group k), scaled to group k (last group uses the last difference); same white-light
factor; done in Stage 2 (traces, white light), then ramps refitted.
- Code: `core.detector.group_difference_1f` (template factor = sum of median group k / sum of the
  difference over the order-1 aperture); `soss.onef_pixels`, `soss.white_light_scale` (shared with
  onef_method='template'; default numerics unchanged), `soss.correct_ramps_1f(ramps, rateints, result)`
  (valid = not DNU/saturated, not at/after a jump, not reference/DNU pixels). Test in tests/test_soss.py.
  Note: the median difference carries the median 1/f of the differences, times the template factor:
  a static (same in every integration) per-group, per-column offset; not a time-series noise.
- Experiment: `validation/soss_group_1f_experiment.py` (seg001; Stage 1 TSO jump, no CFN/group 1/f;
  first-pass rates -> box-only extract_soss -> correct_ramps_1f -> refit). Output
  validation/runs/soss-seg1-group-diff-1f/{no_group_1f,group_diff_1f}/stage1.
- First experiment run (6 min, peak RSS 4.9 GB): template factors 0.99/1.99/2.99/4.00/4.99/5.99 (groups
  1-6); white-light factors 0.9997-1.0102. But int 60 stayed (+9261 ppm, bright-pixel sum): the TSO jump
  flags 97.6% of background pixels in int 60 (31% of bright trace pixels), and the levels excluded groups
  at/after a jump. Background rates show no int-60 offset (ramps split at the jump); CFN does not exclude
  jump flags, so it measures the step. Fix: `template_valid` (jumps excluded) separate from the level
  validity (only DNU/saturated/reference excluded); new test. Stale outputs deleted; rerun started.
- [x] Rerun: int 60 bright-pixel sum +76 ppm (CFN +94, uncorrected +12684); bright trace -0.06 DN/s.
- [x] Stage 2 (template default) s2_group_diff_1f, s2_group_diff_1f_no_stage2_1f, s2_no_group_1f, s2_cfn;
  tables in validation/runs/soss-seg1-group-diff-1f/white_light_rms_without_int60.txt (both cases), plots there.
  RMS ppm (box/poly/GP), all ints | without int 60:
  order 1: group-diff+template 117.8/114.0/116.4 | 118.1/114.2/117.0; group-diff only 119.4/116.7/118.4 |
  119.7/115.0/118.1; CFN+template 118.8/115.2/117.8 | 119.3/115.0/118.2; g1f+template 208.2/202.4/206.5 |
  120.1/118.0/120.0; none+template 928.9/864.0/859.5 | 132.8/130.4/135.1.
  order 2: group-diff+template 144.5/137.3/136.0 | 139.1/132.4/131.1; group-diff only 140.9/134.7/134.1 |
  140.9/135.2/134.5; CFN+template 141.4/133.3/132.6 | 140.2/132.7/131.7; g1f+template 211.7/209.3/207.5 |
  141.7/136.1/135.7; none+template 1344.8/1360.2/1353.2 | 162.4/162.4/160.3.
- Open: order 2, group-diff + Stage 2 template leaves int 60 at about -480 ppm (not with group-diff alone,
  nor CFN + template); per-column-range sums too noisy to localize. Unexplained.

### Full exposure (4 segments): group-difference 1/f vs group 1/f, both TSO jump + Stage 2 template
- Stage 1 per segment (seg001 reused from the one-segment runs): group-diff via
  `soss_group_1f_experiment.py --drop-first-pass` (6 min/segment, peak footprint 10.4 GB);
  group 1/f via `soss_uncal_calibrate.py --group-1f --skip-clean-flicker-noise` (5 min/segment).
  Stage 2: validate.py with onef_method='template' (12 and 16 min). First Stage 2 attempt died on a
  full disk (swap files on the same volume); seg1 experiment FITS/NPZ intermediates deleted (approved).
- Output validation/runs/soss-hatp14b-full-1f/{s2_group_diff_template,s2_g1f_template,comparison}.
  Comparison: `validation/soss_full_comparison.py` (archive = soss_prompt5_runner as reference).
- 100-pt median-filter RMS ppm, all ints (without int 60), poly: order 1 group-diff 118.5 (117.2),
  group 1/f 145.3 (119.9), archive 120.2; order 2 138.9 (137.5), 162.6 (141.8), 144.0.
  Int 60: group-diff +436/-477 ppm (o1/o2 poly; o1 worst is now #255), group 1/f -1965/-1909.
  Transit-fit residual RMS (after the 80-integration trim) poly: o1 120.9 vs 121.8; o2 134.7 vs 138.0.
  Red noise (binning) the same for all three, archive included.
- Depths (poly): o1 6820±234 (group-diff) vs 6776±226 (group 1/f), archive 6846; o2 6694 vs 6633,
  archive 6651. group 1/f / group-diff white-light ratio rises ~+50 ppm in segment 3 (transit bottom):
  consistent with group 1/f (no scene subtraction) removing a flux-proportional part of the trace
  wings, diluting the transit (not verified further).
- Order-2 transmission median uncertainty (poly/GP): 689/741 group-diff vs 800/810 group 1/f.

## Group-difference 1/f as the overall default (user request, 2026-10-18)
- `detector_calibration(group_difference_1f=True)` (new argument, default True; runner
  `[calibration] group_difference_1f`, default written into the resolved config so cached calibrate
  steps get a new hash). `fit_ramps` = `run_ramp_fit` (first pass) -> `group_difference_1f` (corrects
  ramps, refits without loading/saving STScI ramp-fit products; save=True writes
  `*_groupdiff1f_rateints.fits`). Status key `group_difference_1f`; for SOSS it sets
  clean_flicker_noise SKIPPED. Only modes with `detector_steps['group_difference_1f']` (NIRSpec
  PRISM/G395H/G395M, SOSS); MIRI SKIPPED. `fill_calibration_parameters` default False (so fit_ramps
  without detector_calibration is unchanged). Legacy `stage1`/CDS paths untouched.
- `jwst.group_difference_1f_correction(ramps, rateints, mode, **options)`: SOSS -> box-only
  extract_soss + correct_ramps_1f (options to extract_soss); spectral -> median-rate trace (stage2
  start columns, outlier fix, spline), white-light factors as Stage 2 scale_1f (rows/columns/window,
  after its background subtraction), 1/f levels from correct_1f's inner..outer annulus without its
  negative-index wrap, untraced columns masked around the trace extended at its edge values.
  `jwst_models.ramp_1f_validity` shared by both.
- Tests: tests/test_group_difference_1f.py (PRISM synthetic stripes; sparta end-to-end fit_ramps;
  SOSS CFN swap; defaults). Suite 188 passed, 13 skipped. Commits 3370425 (code), a0b230c (docs).
- [x] Real-data NIRSpec check: validation/group_difference_1f_check.py on PID 1118 NRS1 seg001
  (first pass vs corrected, Stage 2 simple/polynomial/gp) -> validation/runs/nrs1-group-diff-1f.
  First run: polynomial optimal extraction failed ('profile rejection removed an entire column'):
  cosmic-ray showers covering most background rows of a column (int 40, cols 617-619; 24 such steps
  in 10 ints) shifted the column level by ~2000 DN, trace included, because jump-flagged pixels were
  kept in the levels (SOSS int-60 fix). Fix (baee093): `shared_fraction=0.5` - jump-flagged pixels
  excluded from a group's levels unless >50% of its valid background pixels are flagged; new test.
  Rerun, 100-pt median-filter RMS ppm (simple/polynomial/gp): first pass 263.8/272.4/297.2 (archived
  reference simple 264.1), group-difference 159.3/178.9/210.4. Seg001 is pre-transit; the ratio
  corrected/first pass drifts ~65 ppm over 2 h. Shared groups: 0. Peak memory footprint 12 GB.
- [x] SOSS seg001 through the default path (CRDS references for the first-pass box extraction),
  validation/runs/soss-seg1-group-diff-check: shared groups only int 60 groups 2-6; RMS (all ints)
  order 1 117.9/114.0/116.5, order 2 144.5/137.4/135.9 - same as the earlier manual run
  (117.8/114.0/116.4, 144.5/137.3/136.0); first pass = 'none + template' (928.9/864.0/859.5).
- [x] User: no double 1/f correction. `load.group_difference_1f` marks the rates (HISTORY, <72 chars so
  FITS keeps one card); stage2 (spectral + SOSS) skips the rate-level 1/f for marked rates
  (`_rate_level_1f`; metadata `rate_level_1f`). Commits 5c8e095, 65ecc17. Cost, 100-pt RMS ppm:
  NRS1 seg1 simple/poly/gp group-diff + Stage 2 159.3/178.9/210.4 -> group-diff only 166.3/185.9/215.4
  (first pass + Stage 2: 263.8/272.4/297.2). SOSS seg1 (earlier runs): order 1 117.8/114.0/116.4 ->
  119.4/116.7/118.4; order 2 144.5/137.3/136.0 -> 140.9/134.7/134.1.
- [x] User: compare 1/f on groups (standard) vs on group differences (CDS) + SPARTA rates.
  Review of the SPARTA fitter (core/ramps.py) vs ideasrule/sparta calibrate.py: same covariance
  (s + 2R^2 diagonal, -R^2 off) and weights (tridiagonal solve instead of the arccosh closed
  form), one-at-a-time rejection; SPARTA's median-residual template stays opt-in. Changes
  (ca3e68a): per-ramp active set (refit only while rejecting or estimate moves > 1e-3 sigma of one
  difference; results no longer depend on chunk neighbours), float32 rates/variances.
  New `core.detector.difference_1f` (563f014): templates = median difference over ints (jumped
  differences excluded), levels = column median of background residual of each difference
  (shared_fraction rule), removed from groups as cumulative sums. `domain='differences'` in
  group_difference_1f_correction / soss.correct_ramps_1f; flags in detector_calibration
  `group_difference_1f_domain`, `ramp_fit_method`, `ramp_fit_options` (54455b0); runner key
  `[calibration] group_difference_1f_domain`. Validation: validation/cds_1f_comparison.py (one
  Stage 1, first-pass JWST rates for traces, 4 variants, Stage 2 with no rate-level 1/f).
  100-pt RMS ppm. NRS1 seg1 simple/poly/gp: groups_jwst 166.3/185.9/215.4, groups_sparta
  167.4/189.0/242.6, differences_jwst 167.6/187.5/217.3, differences_sparta 168.7/187.8/242.0.
  SOSS seg1 o1 box/poly/gp, o2 box/poly/gp: groups_jwst 119.3/116.5/118.1, 140.9/134.9/134.1;
  groups_sparta 114.7/121.1/122.9, 139.0/134.8/135.0; differences_jwst 120.6/119.1/120.5,
  140.4/135.2/134.7; differences_sparta 118.2/124.0/123.7, 138.5/135.9/135.8. No significant
  white-light gain (RMS sampling error ~6-7 ppm). NRS1 levels: domains disagree by 5-14 DN per
  column, growing with group -> check spectroscopic channels next. Second jump pass on corrected
  differences: deferred by user.
- [x] Spectroscopic light curves, NRS1 seg1 (validation/runs/nrs1-cds-1f-spec, 351b195): per-channel
  100-pt RMS at columns (R0) and R=30/100/300, 'corrected' products. All variants within +-0.6% of
  groups_jwst in median per-channel ratio (16-84%: +-1.5-4%), ~half the channels better; excess over
  the error ~1.01 (R0), 1.04-1.14 (binned) for all. SOSS rerun killed by Claude Code during Stage 1
  (low memory); not restarted.
- [x] Images of the group-level 1/f correction (validation/group_1f_panels.py; runs nrs1-1f-panels,
  soss-1f-panels): per group (a) group, (b) minus template, (c) levels, (d) corrected, plus column
  medians over the background pixels. NRS1 seg1 ints 10/100/300; SOSS seg1 has 144 ints, so 10/70/130.
  The recorded call matches the levels recomputed from the templates (1e-4 DN) and (a)-(c) = (d)
  (float32 rounding). Split-half test (background band below vs above the trace, after the template):
  SOSS (133 bkg px/column) bands correlate 0.5 per column, 0.8-0.9 averaged over 4-64 columns;
  NRS1 (10 bkg px/column) 0.1 per column (0.0 in the untraced columns < 450), 0.2/0.4/0.6 over
  4/16/64 columns: the per-column NRS1 level is mostly pixel noise (~20 DN vs ~10 DN coherent);
  rows 0-8 (unused) get worse after the correction (high-pass 24 -> 30 DN). Untraced NRS1 columns
  with clusters of unflagged negative pixels bias levels by up to ~100 DN. Not acted on.
- [x] Literature sweep + data check for a time-domain (pixel-clock) GP 1/f model (no pipeline code;
  scratch scripts in the session scratchpad gp1f/). Timing from headers: TSAMPLE 10 us/pixel (not
  1 us), 12-tick line overhead (jwst NSCleanSubarray nloh=12); NRS1 FASTAXIS=+2 SLOWAXIS=+1
  (t = c*44 + r), SOSS -2/-1 (t = (2047-c)*268 + (255-r)); RAPID, NFRAMES=1, GROUPGAP=0. Groups
  (minus template): pixel-fixed part (kTC/superbias, constant over groups) is 75% (NRS1, sigma 50
  DN) / 50% (SOSS, 31 DN) of the variance, plus line-periodic structure: not stationary in time.
  Group differences or groups centred per pixel over the integration: stationary, PSD white +
  f^-alpha, alpha 1.03 (NRS1) / 0.96 (SOSS), knees ~2 / ~6 kHz; ACF fitted by white + 7-8
  exponentials (celerite real terms) to <1 / 3 DN^2. Hold-out (fake trace band) band-mean rms,
  DN, none / current column median / median on centred groups / GP: NRS1 8.05/7.50/6.20/5.81
  (floor 4.56), SOSS 9.80/5.75/5.58/4.51 (floor 3.05). Neighbouring columns add nothing for SOSS,
  little for NRS1. Awaiting user decision.
- [x] Difference-domain hold-out (scratch gp1f/predict_diff.py): band-mean rms of the group
  differences, DN, none / median on groups then differenced / median on differences / GP per
  difference / GP on centred groups then differenced: NRS1 11.90/10.62/8.80/8.22/8.22 (floor
  6.45), SOSS 14.45/8.36/8.13/6.47/6.47 (floor 4.32). GP per difference = joint model (the
  linear predictor commutes with differencing when masks are shared and frames independent).
- [x] Why SPARTA + GP profiles was worse on NRS1 (242.6 vs 215.4 ppm; runs/nrs1-sparta-gp, scratch
  sparta_gp/). (1) GP optimal extraction returns NaN for a column whose whole aperture is masked
  (mask_dq masks any DQ != 0, e.g. the TSO jump step flags the full trace of a column in an
  integration although its rate is fine); the white light is a nansum, so each NaN is a 600-2500
  ppm dip (JWST rates: ints 6, 64, 109, 354). Polynomial/simple give finite values that the Stage
  2 cleaning replaces. (2) SPARTA writes JUMP_DET for its own rejected differences (~150k extra
  pixel-ints, ~13 trace px/int) -> more masked pixels -> 14 NaN columns instead of 6. Clearing
  those flags: GP 219.1 ppm; dropping the NaN columns in all: jwst 174.7, sparta 179.1, nojump
  178.6 (+3.9 +- 1.0 ppm, block bootstrap); polynomial +1.7 +- 1.7, simple +0.2 +- 0.6. Variances
  of both fits equally calibrated. No pipeline change yet.
- [x] User: no second jump detection in SPARTA after the TSO jump step. 0d4cc25:
  `ramp_fitting.jump_step_options` sets `sigma=None` (unless given) when the TSO jump step ran
  (load.run_ramp_fit via `self.use_tso_jump` from detector_calibration; stage1). Test added; suite
  194 passed, 13 skipped. NRS1 seg1 rerun through the pipeline (runs/nrs1-sparta-gp/sparta_tso):
  provenance sigma None, 0 rejections, JUMP flags identical to JWST's (32964). White light
  (as is / NaN columns dropped) vs JWST: simple 166.9 vs 166.3 (+0.6+-0.6), polynomial 188.0 vs
  185.9 (+2.1+-1.6), GP 219.5/179.4 vs 215.4/174.7 (+4.7+-1.0). GP gap not from jump flags;
  unexplained. Remaining DQ differences: JWST sets NO_GAIN_VALUE (non-trace) and SATURATED on 42
  trace pixel-ints that SPARTA does not. Stage 2 NaN-column issue (mask_dq + GP) still open.
- [x] User approved the Stage 2 NaN fix (GP gap of ~5 ppm: not a concern for now). 9eddb7c:
  `jwst_models.dq_masked` (any DQ but JUMP_DET) used by mask_dq in stage2 (image filling and
  the GP mask) and soss.reduce_soss; the Stage 2 cleaning also replaces non-finite spectra in
  `corrected`. Suite 195 passed, 13 skipped. NRS1 seg1 Stage 2 rerun (runs/nrs1-sparta-gp,
  stage2fix_*): no NaN spectra; white light old -> new, JWST rates: simple 166.3 -> 165.2,
  polynomial 185.9 -> 185.0, GP 215.4 -> 174.6; SPARTA (sigma None): 166.9 -> 165.5,
  188.0 -> 186.9, 219.5 -> 179.2. SPARTA - JWST: +0.4+-0.5, +1.9+-1.6, +4.6+-1.2.
- [~] GP (readout-time) 1/f experiment (user: run it, watch memory, delete regenerable run
  products). validation/runs cleaned 21 GB -> 294 MB (kept png/json/log/txt). celerite2 0.3.3
  installed in the py313 env for the experiment only (not a package dependency).
  validation/gp_1f.py: `gp_difference_1f` replaces core.detector.difference_1f (same templates,
  pixels and shared rule; 5-sigma column clipping + 4-neighbour dilation); kernel white + NNLS
  exponentials fitted to the masked ACF (timescales to `kernel_lines`=200 columns) of 16 ints;
  celerite2 predictive mean at every pixel (exact vs dense to 1e-14; ~5 ms NRS1, ~40 ms SOSS
  frame; never return_var: dense covariance); hold-out band (NRS1: band below the trace; SOSS
  rows 200-215) with per-column and band-sum errors. validation/gp_1f_comparison.py: one variant
  per process (groups_jwst, differences_sparta, gp_sparta), ramps freed before Stage 2, rates
  deleted, --summarize. NRS1 seg1 (runs/nrs1-gp-1f): groups_jwst 165.2/185.0/174.6 ppm,
  gp_sparta 172.2/194.0/185.0 (+7.1+-1.8, +9.0+-2.2, +10.5+-2.0) but per-channel RMS better:
  R0 ratio 0.979-0.984, R100 0.989-0.995, R300 0.983-0.987, R30 ~1.00. Kernel white 73.4,
  correlated 43.0 DN^2; hold-out band-mean rms none 7.74 / median 6.98 / GP 5.41 (floor 3.85).
  Peak memory 4.6 GB per variant. Restarted on request (scratch run_gp1f_rest.sh).
  differences_sparta 167.8/187.7/180.1 (+2.7+-2.5, +2.7+-2.8, +5.5+-2.3 vs groups_jwst), channel
  ratios ~1.00. GP vs differences_sparta: white +4.4+-1.6/+6.4+-1.9/+5.0+-1.6 ppm, but R0
  ratio 0.984-0.987 (92-96% of columns < 1), R100/R300 0.989-0.992. Hold-out (no correction,
  every 5th int, runs/nrs1-gp-1f/holdout): kernel 50/200/1000/4000 columns identical: band mean
  median 6.96 / GP 5.41 (floor 3.84); band sum per pixel none 0.264 / median 0.220 / GP 0.216
  (floor 0.086). So the hold-out does not reproduce the white-light loss; the per-integration
  difference (24-30 ppm rms, lag-1 corr 0.1-0.2) is slow. Hypothesis (untested): GP carries
  flux-correlated residuals of the background pixels nearest the trace (PSF wings, template x
  smoothed white-light factor) into the trace edge pixels. SOSS gp_sparta killed by Claude Code
  (system low memory) during its first ramp fit; not restarted.
- [x] GP detector-effect exploration (user: GP cost not worth it; try modelling other Rauscher
  effects). Scratch gp_explore.py on NRS1 seg1 (runs/nrs1-gp-explore: diagnostics.json,
  variants.json, proxy.npz, delta.npz, logs). Diagnostics of the difference background residuals:
  ACN small (even-odd variance +19% over white; within-column ACF -1.2/-4.2 DN^2 at odd lags vs
  73 white); no readout-asymmetric ringing/crosstalk (corr ~0.005 before and after the trace);
  a per-row pattern common to all columns (sigma ~1.1 DN/row/difference, rows independent, corr
  ~0.2 with the reference columns). gp_1f.fit_kernel gained `frequencies` (ComplexTerm
  exp(-t/T)cos(wt); ACN at w=pi) and `periodic` (line harmonics 2pi m/L, row pattern) and a
  fitted non-negative white term. Hold-out band sum (median 0.231, floor 0.086): gp 0.224,
  gp_acn 0.175, gp_rows 0.188, hybrid (median + GP on its residual) 0.199. White-light proxy
  (aperture sum of the per-group 1/f change / flux) validated on the measured gp_sparta vs
  differences_sparta: corr 0.82 (simple), predicts 167.8 -> 173.5 vs measured 172.2. Proxy
  white light (simple, vs differences_sparta 167.8): median_clipped -0.6+-0.3, gp +5.7+-1.9,
  gp_acn +6.3+-1.9, gp_rows +7.3+-1.9, hybrid -0.6+-0.3, gp_gap2 -7.4+-3.4, hybrid_gap2
  -7.7+-2.5. So the detector terms improve the noise model but not the white light; the only
  white-light gain is a 2-row gap between the trace and the background (hybrid_gap2 ~ its
  median, so the gap, not the GP). Next (not run): median with gapped background through Stage 2.
- [x] White-noise floor of the NRS1 seg1 white lights (user hunch: GP may improve the scatter
  around the slow systematics). Hann periodogram of the white light minus a 100-point median,
  band rms (ppm, simple; vs differences_sparta, 40-point block bootstrap): high (0.25-0.5/int,
  <76 s) 130.3; gp_sparta -0.1+-2.1 (polynomial +4.6+-2.9, gp -0.1+-2.9); point-to-point
  +1.0+-1.3. The GP excess is at low frequency (<0.065/int: +15+-9) and in a periodic feature:
  all variants show a ~89 ppm, 10.75-integration (204 s) oscillation (band 0.065-0.1/int rms
  ~300 ppm, the largest PSD feature). Proxy variants: no change of the floor (gp_acn +3,
  gp_rows +7, i.e. proxy noise ~+3); the gap-2 variants lower mainly the 204 s band (-23+-14,
  -31+-12). Plot runs/nrs1-gp-1f/psd_white_light.png; scratch psd_check.py, psd_bands.py.
- [x] The 204 s white-light oscillation (user: study it). Scratch osc_frames.py reads the NRS1
  seg1 uncal memory-mapped (no Stage 1; 15 s): column-median background (rows >= 8 from a fixed
  trace), 6-sigma group-difference clipping, per-integration spectra, trace y centroid and width,
  white light for aperture half-widths 1-9 rows, row profile, reference columns, bias.
  runs/nrs1-oscillation/frames.npz (10 MB) and oscillation.png; osc_analyse.py. Result: PSF
  breathing. Trace width oscillates at 10.76 int (204 s = 3.4 min; 0.29 mpix, 10 sigma, LS power
  56x median); flux moves between the core row and rows +-2..3 in anti-phase. y centroid
  oscillates at 20.5 int (389 s = 6.5 min, 0.9 mpix, 8 sigma); no x shift, bias, reference
  column or background signal. These are the 3.4 and 6.5 min periods of the NIRSpec
  commissioning paper (arXiv:2211.01459), attributed to IEC heater cycling (astigmatism,
  STPSF jwst_iec_wfe). Amplitude vs half-width (raw): 1 row 203, 2 rows 50, 3 rows 15, 4-9 rows
  25-30 ppm; raw white rms (100-pt) min at 3 rows (134 vs 139 at 2). Pipeline (radius 2) 89-111
  ppm; regression on the encircled-energy ratio EE(1)/EE(9) cuts it to 40-46 ppm and the rms
  172 -> 164 (simple), 198 -> 185 (polynomial), 189 -> 177 (gp); width alone only to 64-79.
  Side finding (open): the raw half-width-2 white light is 139 ppm vs pipeline simple 172 ppm
  on the same metric (difference 101 ppm rms, lag-1 corr 0.35, not cosmic rays).
- [x] Source of the ~100 ppm extra white-light noise of the pipeline vs the raw (uncal) box
  extraction (user: find it). NRS1 seg1, box r=2, 100-pt rms (ppm): raw 140, pipeline 172-175.
  Scratch: source_stage1.py, source_bisect.py, source_bands.py, source_pixels.py,
  source_emulate.py, source_pedestal.py, source_linearity.py, source_rawlin.py; small npz in
  runs/nrs1-oscillation (rates deleted, 8 min to regenerate). Findings:
  (1) Stage 2 adds nothing: the same box on the Stage 1 rates gives 175, corr 1.00 with the
  pipeline. The extra is a fractional mode common to all columns (corr 0.94), not DQ/jumps/CRs,
  not the aperture shape, not the 1/f background rows (raw with rows 3-8: 143).
  (2) Offsets removed after linearity: the per-integration pedestal (frame-wide, 9-11 DN rms,
  not tracked by the refpix constant) goes through the linearity curvature; measured +7.0
  ppm/DN, predicted +6.9 ppm/DN from jwst_nirspec_linearity_0024 and the trace counts. Scratch
  patch removing a pedestal (median of columns 100-450 per group) after refpix: 173 -> 163.
  The per-column, per-group levels L x (f'(c)-1) predict the rest of this term (corr 0.63);
  subtracting the prediction: 163 -> 153.
  (3) Linearity itself on clean raw data: 140 -> 158 (r=2), 133 -> 144 (r=3); the fast band
  rises 110 -> 120-124 for all apertures (unexplained); the 204 s band rises at r=2 (197 ->
  238; uncorrected nonlinearity was hiding part of the breathing loss) but falls at r=3-4.
  (4) The 1/f template white-light scale (whole-frame sum of the first-pass rates) is mostly
  1/f: 830-1380 ppm rms, corr 0.14 with the true white light; ~12 ppm effect (emulation).
  (5) Group-difference background rows are asymmetric about the trace ([int(c)-3, int(c)+3)
  excluded; e.g. centre 13.95 keeps row 16 at +2.05 px).
  Proposed (not done): remove the 1/f levels and pedestal before linearity (or subtract
  level x f'(counts) after it), aperture radius 3, scale from the aperture of 1/f-corrected
  rates, symmetric background rows; then check the linearity fast-band increase.
- [x] 1/f before linearity (user: run the test; if it lowers the white-light rms, migrate).
  Test (scratch prelinear_test.py, variant groups_jwst_prelinear of gp_1f_comparison, NRS1
  seg1, default groups domain + JWST ramp fit, r=2): levels measured as before, then each
  group rebuilt as f(f^-1(data + L) - L) (Newton inversion of the CRDS polynomial; 0.07% of
  group pixels not inverted, kept). White light 165.2/185.0/174.6 -> 154.7/177.6/165.9 ppm
  (-10.5+-2.9, -7.3+-2.6, -8.6+-2.8; simple/polynomial/gp); channel ratios 0.995-1.001; peak
  3.2 GB; correction +66 s. Migrated (0e01420): core.detector.linearity_polynomial and
  offsets_before_linearity, jwst_models.linearity_coefficients (CRDS file from
  meta.ref_file.linearity, subarray cut, NO_LIN_CORR/non-finite -> identity),
  group_difference_1f_correction(before_linearity=True default; both NIRSpec and SOSS paths;
  diagnostics before_linearity, linearity_not_inverted; skipped without a linearity
  reference). Tests: exact inversion, 30x lower slope error on a curved synthetic scene,
  no-reference None. Suite 198 passed, 13 skipped. Docs: CHANGELOG, nirspec and soss guides.
  Not validated on SOSS (memory). Still open: aperture radius 3, the 1/f template scale,
  symmetric background rows, linearity fast-band increase.
- [x] Literal move of the 1/f step before the linearity step (user: test whether it gives the
  same results as the inversion). Scratch moved_test.py: first pass (Stage 1 + JWST ramp fit;
  rates and groupdq kept in validation/runs/nrs1-gp-1f/first_pass), then Stage 1 again with
  LinearityStep.call wrapped to run group_difference_1f_correction(before_linearity=False) on
  the refpix-corrected ramp (first-pass rates and groupdq), then linearity, dark, final fit.
  White light 152.8/175.1/163.2 ppm (moved - inversion: -1.8+-2.0, -2.5+-2.7, -2.7+-1.7).
  But the rates gain +0.78 DN/s in every pixel (rows uniform; pixel-level difference after
  removing column offsets 0.037 DN/s; per-integration column scatter 0.49 DN/s; per-column
  light curves differ by ~930 ppm; DQ and NaNs identical; not the dark, corr 0.02). Cause:
  core.detector.group_difference_1f scales one difference template per group by a factor
  fitted in the aperture (group_scale); on raw counts the bright aperture is non-linear
  (group_scale 1.009 ... 20.94 for groups 1-20), so the template over-subtracts the fainter
  1/f background pixels by a growing amount, the levels get a -0.80 DN/s slope, and removing
  them adds it to every column. Stage 2 background subtraction (static median) hides the
  constant part. The literal move needs a template valid on raw counts (e.g., the median of
  every group, no fitted factor), and two Stage 1 passes (peak 4.7 GB vs 3.2 GB).
- [x] Literal move with a per-group median template (user: try it). Scratch moved_test.py
  `moved median keep`: as the literal move, but core.detector.group_difference_1f replaced
  by a copy whose template of every group is the median over integrations of that group
  divided by the white-light factors (no fitted group_scale). The uniform offset is gone
  (levels flat over groups, slope 0.001 DN/s; background row medians as the first pass).
  White light 153.1/174.9/164.7 ppm (vs inversion -1.5+-1.5, -2.7+-2.4, -1.3+-1.4). Per-
  channel RMS ratio to the inversion: R0 0.991-0.993 (16-84% 0.976-1.004), R100 0.994-0.998.
  Far-background (rows 0-5, 28-31) per-integration column scatter: first pass 0.29, inversion
  0.52, moved median 0.41 DN/s. Pixels vs inversion: identical DQ/NaNs, per-integration
  column offsets differ by 0.50 DN/s robust sd (level measurement), pixel level 0.024 DN/s.
  Not separated yet: the median template alone (after linearity) vs the move.
  Rates kept: first_pass, groups_jwst_prelinear, groups_jwst_moved_median (~1.5 GB).
- [x] Median template after linearity (user: run it). Scratch moved_test.py
  `inversion_median`: the committed correction (levels after linearity, removed before it by
  inversion) with the per-group median template; variant groups_jwst_prelinear_median.
  White light 154.2/175.4/165.4 ppm. Same template, inversion vs literal move: rates agree
  (column offsets 0.018 DN/s robust sd, pixels 0.001 DN/s), white light +1.0+-0.6,
  +0.5+-1.1, +0.7+-0.6 ppm, channel RMS ratios 0.998-1.000. Median template vs scaled
  difference template (both by inversion): white -0.5+-1.2, -2.3+-2.3, -0.5+-1.2 ppm;
  channel RMS R0 0.991-0.992 (16-84% 0.975-1.003), R100 0.995-0.996; far-background column
  scatter 0.52 -> 0.40 DN/s. So the move and the inversion are equivalent; the channel gain
  is the template. Peak memory of this run 4.6 GB (run_variant, as the literal move's 4.7 GB),
  so the earlier 3.2 GB of groups_jwst_prelinear is not a like-for-like comparison.
- [x] Median template + 1/f before linearity as the default (user: adopt, make default,
  commit). f57f497: core.detector.group_difference_1f(template='median' default |
  'difference'; scale_pixels optional); jwst.load.group_difference_1f rebuilds the input
  ramps up to linearity (_ramps_before_linearity: steps whose input status was None and are
  COMPLETE, products not saved; first-pass groupdq kept), corrects, then linearity, post-
  linearity and post-jump steps (_ramps_after_linearity), refit; falls back to correcting
  the calibrated ramps if the inputs were linearized, linearity did not run, or
  template='difference'. diagnostics['before_linearity']. _run_step helper used by
  detector_calibration. Removed the inversion (offsets_before_linearity,
  linearity_polynomial, linearity_coefficients, before_linearity). Tests: median template on
  non-linear ramps, class flow with stand-in steps, fallback; suite 198 passed, 13 skipped.
  NRS1 seg1 package run (variant package_default): rates identical to the scratch
  groups_jwst_moved_median (0.000 DN/s), white light 153.1/174.9/164.7; Stage 1 peak 5.1 GB.
  a833620: _reload_status keeps group_1f, group_difference_1f and SKIPPED statuses when
  detector_calibration reloads saved linearity/jump products (a save=True rerun skipped the
  correction). Not validated: SOSS (memory). Rate files of the variants deleted.

## Self non-linearity correction, NRS1 HAT-P-14 b seg1 (2026-10-22/23, in progress)

Scratch scripts nl_*.py; products in validation/runs/nrs1-nonlinearity/seg001 (not committed).
- [x] Per-pixel non-linearity of the median ramps (391 integrations, raw = 1/f-corrected ramps
  before linearity, dark-subtracted). Late/early slope change of trace pixels > 500 DN: raw
  +0.08% (robust sd 1.9%), CRDS linearity +1.35% (2.1%). Raw cores sublinear (to -10% at
  26k DN), shoulders superlinear at the same counts; CRDS residual = -2.66 own/1e4 + 2.60
  neighbours/1e4 (%): charge sharing. Aperture sums: CRDS +0.94% superlinear; predicted
  transit-depth factor of CRDS 1.0056 (16-84% 1.0030-1.0083), ~35 ppm on HAT-P-14 b.
- [x] Self correction (h(x) = x + a2 x^2 [+ a3 x^3 > 5000 DN], median ramp, OLS, outlier mask,
  CRDS c1 as gain): slope-change sd 0.33% in sample, 0.75% even/odd cross-validated.
- [ ] Light curves of the self/residual variants, seg2/3 out of sample: nl_chain_all.sh was
  killed for low memory (raw copy); fixed (memmap of raw.npy), not restarted.
- [x] Modelling study (user: Chebyshev, bias per integration, up-the-ramp correlations).
  nl_study_extract.py + nl_study.py {noise, neighbours, bias, fits, sim}; logs in
  scratchpad/nl_logs/study_*.log. Cross-validation: fit on even integrations, test on odd.
  Noise: read 7.08 DN/group; difference covariance = read (lag 1, -sigma^2) + Poisson, lags
  2-4 < 1% of the variance. Photon transfer (var/mean of differences, late/early): core
  -7.1% vs mean -8.9% (>15k DN); shoulders var/mean -0.4 to -2.6% while the mean is +1.4 to
  +1.5%: the shoulders' superlinearity is charge arriving from neighbours. Horizontal
  neighbour correlation 1.6-4% (IPC), no early-late growth; vertical 6-17% (shared column
  noise). Bias: per-pixel offset per integration ~30 DN rms (reset-like), common mode 1.2 DN
  rms; zero charge at group -0.99 (reset one frame before group 0). Impact on the white light
  -3.5 ppm per DN of common offset: 4 ppm (common) and 3 ppm (per-pixel) per integration.
  Fits (held-out chi2/18 by 500-2k/2-5k/5-15k/>15k DN; null 1.03): CRDS 1.7/6.1/54/20; median
  OLS cubic 1.8/1.7/1.6/1.5; mean GLS cubic 1.6/1.5/1.4/1.3. Chebyshev vs power: same fit
  (held-out metrics identical), condition 1.3-16 vs 160-4e7, coefficient correlation
  0.13-0.82 vs 0.99. Degree: 2 leaves curvature > 15k DN (chi2 2.5), 4-6 double the
  rate-factor scatter and worsen the held-out chi2. Joint fit (all ramps, free intercept and
  slope per integration) biased for faint pixels (errors in variables): slope change -0.47%
  at 500-2000 DN; simulation -0.7% rate, depth factor 0.9936. Mean ramp + GLS (read +
  Poisson covariance) unbiased in the simulation, scatter 0.75/0.30/0.17/0.11% (median OLS
  1.12/0.47/0.27/0.16%); empirical covariance = parametric. Background pixels: held-out
  chi2 1.6 from a static per-pixel group pattern (1.2 DN rms, reproducible between halves)
  missing from the dark reference: the chi2 floor, not non-linearity. Depth factor per
  column (truth: the other half): CRDS 1.0064, self 1.0000 +- 0.0010 (median OLS 0.0015).
- [x] Self correction switched (user: covariance-weighted Chebyshev, degree 3 for every pixel,
  so coefficients are comparable): nl_analyse.py fits the mean ramp (GLS, read 7.08 DN +
  Poisson 1.44 e/DN covariance), h = (x + a2 (top/2) T2 + a3 (top/2) T3 - zero)/slope on
  [0, top = 1.02 x final], h(0) = 0, h'(0) = 1; rate-factor outlier mask kept, CRDS c1 gain.
  Seg1: reliable 10937/10970 pixels > 500 DN; slope change in sample +0.01% (sd 0.16%),
  cross-validated -0.00% (sd 0.45%; median OLS 0.75%). Aperture: self +0.01%, CRDS +0.93%;
  CRDS depth factor 1.0056 (unchanged). Old fit kept as scratch nl_analyse_median_ols.py.
- [ ] nl_chain_all.sh restarted 2026-10-23 with these coefficients (seg1-3 variants, Stage 2,
  own fits of seg2/3). First attempt: seg1 self Stage 2 failed ("profile rejection removed an
  entire column", integration 336): a cosmic-ray jump took pixel (19, 658), mean ramp 780 DN,
  to 16000 DN, where the cubic h gave -2e5. h is now extended outside its fitted range [0,
  top] by the straight line with h's value and derivative at the end; variants rerun.
  Chain killed by Claude Code for low memory during seg3 variants (seg1, seg2 complete; seg3
  has raw.npy and rates_jwst only).
- [x] Seg1+2 results (user: run on seg 1 and 2). White light (100-pt rms ppm, simple/poly/gp):
  seg1 jwst 153.1/174.9/164.7, self +3.8+-1.2/+9.2+-3.4/+7.2+-2.8, residual +4.7/+8.2/+8.2;
  seg2 jwst 147.3/173.5/163.1, self +3.4+-0.8/+3.9+-3.7/+9.4+-1.7, residual +3.7/+9.4/+8.0.
  Channel rms ratios to jwst 0.996-1.006 (R0/R100/R300 slightly below 1, R30 slightly above).
  self/jwst white-light ratio: rms 14-22 ppm, slow (lag-1 0.75-0.83, point-to-point 7-10
  ppm); seg1 integrations 42-46 dip 100-180 ppm (not yet explained). Depth / jwst (seg1+2,
  nl_depth.py): self 0.9925+-0.0031 (simple), 0.9947+-0.0037 (poly), 0.9909+-0.0046 (gp);
  residual 0.9951/0.9970/0.9940 (+-0.003-0.004); consistent with CRDS 0.5-0.6% too deep.
  Transit shape poorly constrained without seg3 (reference depth 4562-5861 ppm by method).
  Transfer (nl_transfer.py, seg1 h on seg2 mean ramps and back): slope change median -0.03%,
  sd 0.35% (own fit 0.16%, uncorrected 1.4%); rate other/own fit +0.01% (sd 0.5%).
  Coefficients seg1 vs seg2 (same pixels): a2 correlation 0.991 (1.000 above 10k DN, 0.56
  below 3k DN), a3 0.45 (0.96 above 10k DN), slope 0.95, zero/top 0.98.
- [x] Seg3 run (user: run seg 3); stage 1 peak 4.6 GB. Seg3 white light (100-pt rms ppm,
  simple/poly/gp): jwst 164.5/181.9/178.8, self +3.7+-0.9/+7.6+-4.3/+7.3+-1.5, residual
  +4.5/+13.4/+7.5; channel rms ratios 0.996-1.008. Own fit: slope change self +0.00% (sd
  0.16%), crossed sd 0.49%. Transfer seg1 or seg2 h -> seg3: sd 0.33-0.34%, rate +0.004%/
  -0.009%; coefficient correlations as seg1-seg2 (a2 0.991, a3 0.45; > 10k DN 1.000/0.96).
- [x] nl_depth.py transit fit fixed: unbounded and in absolute BJD it did not converge (seg1-3:
  rp < 0; seg1+2 numbers above unreliable). Now bounded, time relative to the data middle,
  best of 6 starts: rp 0.0823, a 9.15, inc 84.3, b 0.91, residual rms 156 ppm. Depth / jwst,
  seg1-3, simple/poly/gp: self 0.9954+-0.0011 / 0.9964+-0.0022 / 0.9944+-0.0017; residual
  0.9969+-0.0010 / 0.9971+-0.0020 / 0.9962+-0.0015. Self agrees with the aperture-sum CRDS
  factor 1.0056 (1/1.0056 = 0.9944): CRDS makes the transit ~0.45% (~30 ppm) too deep. R100
  self factors flat with wavelength (quartiles 0.9948-0.9966; slope -2.0+-1.2 per mille/um).
- [ ] NRS2 study (user: same study on NRS2; NRS1 raw/groupdq/rates deleted for space, 11.5
  GB). Scratch scripts take NL_DETECTOR / NL_COLUMNS; nl_chain_nrs2.sh. NRS2 Stage 2 failed
  first ("trace/aperture extends outside the detector"): the trace rises from row 12.6 to
  30.5 of the 32-row subarray, the optimal aperture leaves it at column 1968, and the range
  detector (a port of the original C RangeDetector) only handles a rising trace leaving
  through row 0. Package unchanged; nl_stage2.py re-registers G395H with NRS2 xend 1900 (open
  question for the package: NRS2 G395H default xend 2043 fails on this target).
  Seg1 (columns 5-1899): raw slope change -0.74% (aperture sum -1.85%), CRDS +0.51% (sum
  +0.41%; core +0.3%, shoulders +0.6 to +1.7%), self -0.02% (sd 0.20%, crossed sd 0.52%);
  reliable 10347/10360. Predicted CRDS depth factor (aperture) 1.0030 (NRS1 1.0056). White
  light (simple/poly/gp): jwst 208.4/215.0/215.0, self -1.0+-0.6/-1.4+-0.7/-1.2+-0.8,
  residual -0.8/-1.0/-0.8; channel rms ratios 0.994-0.998. Chain killed by Claude Code for
  low memory during the seg2 extraction (seg1 complete).
  Restart (user: yes): seg2 complete, killed again for low memory during the seg3
  extraction. Seg2: raw slope change -0.66%, CRDS +0.55%, self -0.00% (sd 0.20%, crossed
  0.53%). White light (simple/poly/gp): jwst 203.6/209.7/209.9, self -1.1+-0.5/-0.7+-0.5/
  -0.6+-0.5, residual -0.7/-0.3/-0.5; channel rms ratios 0.995-0.998. Transfer seg1 h ->
  seg2: slope change +0.03% (sd 0.39%; own 0.20%), rate other/own fit -0.09% (sd 0.57%;
  NRS1 +0.01%); a2 correlation 0.958 (0.994 above 10k DN), a3 0.44.
- [x] NRS2 seg3 (user: yes), chain complete. Seg3: raw -0.58%, CRDS +0.63%, self +0.02% (sd
  0.20%, crossed 0.54%). White light: jwst 195.7/202.3/203.0, self -1.1+-0.7/-0.7+-0.6/
  -1.1+-0.6, residual -0.4/-0.1/-0.6; channel rms ratios 0.995-0.998 (NRS2 self lowers the
  noise slightly on every segment; NRS1 raised the white light by 3-9 ppm).
  Depth / jwst, NRS2 seg1-3 (rp 0.0833, a 9.21, inc 84.35), simple/poly/gp: self
  0.9962+-0.0007 / 0.9961+-0.0007 / 0.9962+-0.0007; residual 0.9967 / 0.9966 / 0.9967 (+-
  0.0005). Predicted from the aperture sums 1/1.0030 = 0.9970. R100 quartiles 0.9951-0.9974,
  slope +1.2+-0.7 per mille/um. Transfer: seg1 h on seg3 rate -0.07% vs own (seg1 on seg2
  -0.09%), seg2 h on seg3 +0.01%: the seg1 (out-of-transit, first) fit differs from the later
  ones by ~0.08% in rate (uniform per segment, so absorbed by the per-segment baselines);
  a2 correlation 0.957, a3 0.43.
- [x] Figures (scratch): nl_levels.py (bright / half / faint pixels: CRDS and self corrections,
  line-fit residuals; seg1 of each detector) and nl_tso.py (white light seg1-3, simple
  extraction, CRDS vs self, transit fits, residuals, ratio, rms vs bin). Transit residual rms /
  pipeline error (white-light error from the R0 column errors, 1/sqrt(sum 1/sigma^2)): NRS1
  CRDS 155.4/106.5 = 1.46, self 159.2/107.5 = 1.48; NRS2 CRDS 202.7/143.1 = 1.42, self
  201.9/143.6 = 1.41 (columns: excess ~0.99, so the white-light excess is common to the
  columns). The self/CRDS dip (100-180 ppm) is at integrations 42-48 of seg1 on both
  detectors: an event in the exposure, not in one detector's fit (not yet explained).
- [x] Viewer nl_inspect.py (scratch; user: image + light-curve residuals with integration and
  group sliders). The self/CRDS dip (seg1 integrations 42-48) found with it on NRS2: a
  two-row band of positive offset in raw - dark, the same in every group (an additive offset of
  the whole ramp, not charge), sweeping down one row per integration from row ~29 (integration
  30) to row 0 (~60) and growing from ~80 to ~290 DN; it crosses the trace rows 12-17 at
  integrations 41-47. Trace position unchanged (shift < 0.01 px). An offset c changes the
  linearized slope by about c x the curvature of the correction, which differs between CRDS
  and self, hence the dip in their ratio (and a bias in both). Not corrected by the reference
  pixel step. Same integrations on NRS1 (raw deleted, not inspected).
- [x] Ramp viewer in the package (user: utils and the dataset object; groups and integrations;
  user-selected ramps): `src/inspection.py` (`RampViewer`, `inspect_ramps`, `estimate_trace`;
  exported from `ts.utils`), `ts.jwst.load.inspect_ramps(stage, segments)` with stage
  'calibrated', 'input' or any detector step (input ramps calibrated again up to it, without
  saving; `_apply_step` factored out of `_run_step`). Middle panel: aperture mean and
  background median of the image mode against the integrations or the groups ('a'), with new
  jumps. Guide docs/guides/inspecting-ramps.md, API entry, changelog. tests/test_inspection.py
  (moving band: in the aperture only while it crosses, in group 0 of the increments only).
  Real NRS2 seg1 raw (391 x 20 x 32 x 2048, memory map): open 7 s, groups axis first time 10 s,
  1.5 GB peak.
- [x] Moving row band, correction study (user: row term in the 1/f correction, training from
  integrations off the trace, literature). Literature: Albert et al. 2023 (NIRISS/SOSS,
  arXiv:2306.04572, sec. VII.2.1): two noisier rows (sigma ~100 adu) moving one row down per
  integration, linked to the full-detector reset after each subarray integration; not
  corrected there. NRS2 seg1 (scratch nl_band*.py): two rows, offset +20 DN (int 29) to +360
  DN (int 59), smooth in time (~11 DN/int; trained quadratic predicts 41-48 within 5-8%), the
  same in every group, gone at 61; uniform along the row in its median (+-15 DN) but with
  pixel scatter 115-205 DN (normal 25), not repeatable between integrations (correlation
  ~0.05), so only the row mean can be trained. Per-pixel reset level (line through groups 0-3
  to group -1) removes it to 6-8 DN. Physics: within-row regression (slopes from groups 6-19,
  disjoint from the reset estimate) of the raw-slope change on the change predicted by the
  CRDS curve from each pixel's own offset: 0.80 +- 0.16 (0 if electronic; ~0.67 for the self
  curvature): the offset is in the pixel (reset level), so linearity must see it. Hence
  subtracting it before linearity (row, trained, reset variants) is wrong: lin/raw at 41-47
  goes from +219 (CRDS) / +147 (self) to ~0 and leaves a -180..-240 ppm white-light dip.
  The band biases the 1/f column levels (median of rows 3-8 from the trace): other rows -2
  DN (-4 max) during the band; re-measuring without the band rows: +53 ppm raw at 41-47, +23
  ppm through linearity. Row term as its variation over groups only (keeps the band): white
  rms 198 -> 174 ppm. 1/f levels from all rows > 6 from the trace (~19 vs ~10 pixels per
  column): white rms 198 -> 160 ppm on clean integrations (not band related). self/CRDS at
  41-47 stays -73..-82 ppm with the correct treatments (the two curves differ at offset counts).
- [x] 1/f background rows sweep, NRS2 seg1 (user: rows 3-10 from the trace, a few to all
  rows beyond; scratch nl_onef_rows.py, nl_onef_rows_plot.py, figure
  onef_rows_nrs2_seg001.png). Levels re-measured on raw.npy (already package-corrected; the
  median being shift-equivariant, this replaces the package's levels) from inner <= |row -
  trace| < inner + width, inner 3..10, width 1, 2, 3, 4, 6, 8, 12, all. CRDS white rms, ints
  25-65 excluded: package pixels (3-8, ~10 px/col) 164.5; needs >= ~10 px/col (width 1: ~900-
  1160, width 2: 360-680, width 3: 190-440); best 4-all 158.5 and 3-all 159.3 (-6.0 +- 2.9 and
  -5.2 +- 2.7 ppm against the package pixels, bootstrap); inner >= 8 worse (one-sided, fewer
  pixels: 10-all 170). Binned (10) rms 51.4 -> 49.2. Correction of the previous entry: the
  198 -> 160 was mostly not the rows. The package correction is not idempotent: applying
  core.detector.group_difference_1f again to its own output (same pixels, white-light
  factors, masks; nl_onef_package.py) gives 198.1 -> 165.3 ppm (second-pass levels vary by
  0.4-0.6 DN per column in time); template from corrected ramps. Not explained yet. Package
  pixels are asymmetric (int(center) +- 3: at column 0, centre 12.63, row 15 at 2.4 px is a
  background pixel and row 9 at 3.6 px is not); package white-light factors differ from
  aperture-sum ones by 570 ppm rms (correlation 0.31), with no rms effect.
- [x] Why the second 1/f pass helped (user: template noise or white-light factors? passes
  3-5?). NRS2 seg1 Stage 1 rerun with the checkout (scratch onef_extract.py; 440 s, 4.7 GB):
  the uncorrected input of core.detector.group_difference_1f saved
  (validation/runs/nrs2-onef/seg001/orig.npy, 2 GB, and onef_inputs.npz: masks, pixels,
  factors, levels). Pass n = one pass on the input with the template of the pass n-1 output
  (median shift-equivariant), scratch onef_passes.py; pass 1 reproduces the package levels
  exactly. CRDS white rms (ints 25-65 excluded): package factors, passes 1-5: 198.1, 198.3,
  198.3, 198.3, 198.4 (levels change 0.41, 0.17, 0.08, 0.04 DN): more passes do not help;
  template perturbations (T1 - T2 column-common or per-pixel, shuffled) change nothing.
  Factors: aperture-sum 165.8, unity 163.7 (seg1 is out of transit), package factors median
  filtered over 51: 164.0 (25: 167.9), iterated (factors from the white light of the
  previous pass, window 5; onef_scales.py): 164.9, 165.0, 165.0. Cause: the package factors
  (first-pass rates, full frame, window 5) scatter by 2678 ppm about a smooth curve; the
  white light moves by 0.040 ppm per ppm of factor error (correlation 0.9997): 0.04 x 2678 =
  107 ppm, in quadrature with 164 gives 196. The earlier "second pass" gain came from
  factors of the final (1/f-corrected) rates (541 ppm scatter), and the earlier "factors do
  not matter" test used those, not the package's. Full-frame last-first sums: 9238 ppm
  scatter uncorrected, 5471 ppm after the 1/f levels.
- [x] Group 1/f study for PRISM (PID 3969 obs 1, Kepler-12, NRS1 SUB512, 5827 x 5 per
  segment; seg1 and seg3 downloaded to validation/data/prism_3969) and SOSS (PID 1541 obs 1,
  seg1 out of transit, seg3 in transit). Scratch onef_extract.py (both 1/f code paths; saves
  the uncorrected input, masks, pixels, factors, levels, geometry), onef_study.py (passes,
  factors, sweep with iterated factors), onef_summary.py (rms about a 51-integration running
  median, 5-sigma clipped; bootstrap errors). Pass 1 reproduces the package levels exactly
  in all four. Uncorrected white light (no linearity). Inputs deleted after each study.
  Passes: no effect anywhere (template converged). Factors: PRISM (package window 200)
  775/786 ppm for package, iterated and unity alike (coupling 0.027 wide aperture, 0.007
  tight); SOSS (package factors from the order-1 aperture of the first-pass rates, no
  filter) package 111.6/109.0, iterated 112.4/109.7, unity 110.6/108.0 (seg1 clipped at
  integration 60, +1% outlier; coupling 0.015, so unity in transit would lower the depth by
  ~1.5%): iterating does not help SOSS (feeds white-light noise back). Pixels: SOSS flat (all
  inner 15-47 x widths >= 8 within +-1.5 ppm of the package's 27-px mask); PRISM all rows
  beyond 3 vs the package's 4-15: tight aperture (2.5) -9.3 +- 1.6 / -8.0 +- 1.7 ppm (1.5%),
  wide aperture (the mode's 10) -58 +- 5 / -62 +- 6 ppm (7.5%), but there the 1/f rows lie
  inside the aperture (as the package's 4-15 do), which also pulls each integration toward
  s_i T (self-subtraction): the wide gain is not all noise reduction. Open: PRISM default 1/f
  rows (4-15) overlap its default aperture (10).
- [x] Bug fixed (f6e22bd): soss.correct_ramps_1f overwrote its template argument with the
  median rate, so the default SOSS fit_ramps raised since f57f497; regression test added.
- [x] One function for the group 1/f correction (871890e): jwst.group_difference_1f_from_traces
  (traces, median rate, background -> distances, 1/f pixels, aperture, white-light factors,
  core correction) and jwst.group_1f_settings (the per-mode table). NIRSpec and SOSS only
  find the traces. Outputs identical on synthetic PRISM, G395H and SOSS scenes, both
  templates and domains (scratch onef_equivalence.py; SOSS up to apertures at exactly
  half-integer distances; scipy's median_filter is not reproducible for windows longer than
  twice the data, so the check uses a numpy filter). The mode differences, now explicit:
  NIRSpec 1/f rows from floor(trace) - 0.5 (0.5-1.5 rows below the trace), traces extended
  to all columns, factors from a fixed rectangle (G395H the full 32 rows) of the first-pass
  rates, NaNs as zero, normalised by their median, filtered over 5 (G395H) or 200 (PRISM)
  integrations; SOSS 1/f pixels > 27.5 px from the nearest order (center), 4 edge columns
  out, factors from the order-1 aperture relative to the median rate, unfiltered.
  Template question: the median template is normalised (median_i of x_i/s_i), but the whole
  pixel is divided by s_i, also what does not transit (bias residual, dark, sky): with
  x = A + s_i S + f, the background residual is A (1 - s_i) + f, so A (1 - s_i) is taken as
  1/f and removed from the aperture; noise in s_i leaks the same way. That is the measured
  coupling (G395H 0.040, PRISM 0.027/0.007, SOSS 0.015 = (A + S) of the 1/f pixels x
  aperture rows / aperture flux), and the A part of it biases the depth by that fraction.
  The 'differences' domain template (core.detector.difference_1f) is not normalised at all
  (median of the raw differences, then times s_i). G395H gained most from iterating only
  because its factors were the noisiest (2678 ppm x 0.040 = 107 ppm). Proposed next:
  per-pixel two-term templates (x = a + s_i b, robust), one factor definition (aperture
  white light, window in time) and 1/f pixels from the trace center, for all modes; depth
  bias on a full transit.
- [x] Restart after the 2026-10-26 machine freeze (full-segment Stage 1 of G395H NRS2 seg1
  reached a ~10 GB footprint with a PRISM download alongside; swap filled the disk). jwst
  steps called alone deep-copy their input; patching that (make_copy=False) was not enough.
  New extraction (scratch onef_extract3.py, chain.sh): each segment in 3 chunks of
  integrations through the package flow up to the group 1/f call, 2-3 GB peak; the saved
  inputs reproduce the package's chunk levels to 0.003 DN rms (levels 14.7 DN rms; float16).
  Memory watchdog (job footprint incl. compressed, swap, disk). Deleted the G395H NRS1 uncal
  (re-downloadable); auto mode refused deleting the nrs2-nonlinearity intermediates (12 GB).
- [x] Homogeneous group 1/f method, G395H NRS2 (PID 1118 obs 5, segs 1-3, transit in 2-3,
  ~6600 ppm; scratch onef_homog.py, onef_homog_summary.py; results
  validation/runs/onef-full/g395h/homog_seg00?.npz). Per segment, as the package. Variants
  template/pixels/factors: med = median_i(x_i/s_i) (package), two = robust per-pixel fit x =
  a + s_i b (3 x 5-sigma clipping); pkg pixels (floor - 0.5, 3-8 rows, 9.4 px/col) vs new
  (trace centre, >= 3 rows, all; 26 px/col); pkg factors (32-row rectangle, window 5;
  2400-2800 ppm scatter) vs new (aperture of the first-pass rates / median rate, window 300 s
  = 17 ints; 170-190 ppm). White light = aperture-2 sums of per-pixel OLS slopes (no
  linearity). rms about a 51 median, all segments: raw 819, med/pkg/pkg 198.1, two/pkg/pkg
  259.9, med/new/pkg 176.5, med/new/new 175.3, two/new/new 176.0 (-22 +- 3 vs package). Depth
  change vs raw (regression of corrected - raw on s - 1, block bootstrap): all within +-1%
  (+-0.8); paired vs two/new/new: med/pkg/pkg -0.16 +- 0.18 %, med/new/pkg -0.67 +- 0.21,
  med/new/new -0.76 +- 0.23 (median template shallower), two/pkg/pkg +2.61 +- 0.44 (two-term
  with noisy factors: attenuated b, worse rms). So the two-term template needs clean factors;
  with them it matches the median template's rms and differs in depth by ~0.7%.
- [x] Homogeneous group 1/f method, PRISM (PID 3969 obs 1, Kepler-12, segs 1-5, all 5
  downloaded; transit ~1.7%; results validation/runs/onef-full/prism/homog_seg00?.npz; inputs
  deleted after each segment). New pixels: trace centre, >= 11 rows (one beyond aperture 10;
  10 px/col vs the package's 21 in rows 4-15); new factors: aperture-10 rates, window 300 s =
  265 ints (unfiltered 7600 ppm scatter, filtered 110; package 900-1000). rms all segments,
  aperture 10 / 2.5: med/pkg/pkg 753.6 / 571.9, two/pkg/pkg 993.8 / 625.1, med/new/pkg 883.6
  / 579.0, med/new/new 883.6 / 579.0, two/new/new 883.3 / 578.9. Factors and template: no
  rms effect; pixels outside the aperture: +130 ppm (wide; half the pixels, and the
  package's in-aperture rows may self-subtract) / +7 (tight). Depth, paired vs two/new/new:
  med/pkg/pkg -0.36 +- 0.09 % / -0.09 +- 0.02, med/new/new -0.24 +- 0.02 / -0.06 +- 0.00
  (median template shallower, as G395H's -0.76). Open: PRISM pixels (inside the aperture or
  not); the depth shifts are small (< 1%) in both NIRSpec modes.
- [x] Homogeneous group 1/f method, SOSS (PID 1541 obs 1, segs 1-4, transit ~5800 ppm;
  results validation/runs/onef-full/soss/homog_seg00?.npz). Pixels unchanged (the package's
  are already centre-based, > 27.5 px from any order; 133 px/col); new factors = the
  package's (order-1 aperture / median rate) median filtered over 300 s = 9 ints (scatter
  848/242/331/312 -> 93/179/272/247 ppm; seg1 has the integration-60 outlier). rms all
  segments, aperture 15.5: med/pkg/pkg 127.2, two/pkg/pkg 129.8, med/new/new 126.7 (-0.5 +-
  0.1), two/new/new 127.0. Depth, paired vs two/new/new: med -0.13 +- 0.57 % (not
  detectable). Summary over the three modes: the factor definition matters only where the
  package's factors were noisy (G395H); with clean factors the two-term template matches the
  median template's rms everywhere and makes the depth 0.76 +- 0.23 % (G395H), 0.24 +- 0.02
  (PRISM wide), 0.06 (PRISM tight) and 0.1 +- 0.6 % (SOSS) deeper; 1/f pixels from the
  trace centre beyond the aperture help G395H (-22 ppm), are neutral for SOSS, and cost
  PRISM +130 ppm (wide aperture) / +7 (tight). All chunked runs: footprint <= 4.5 GB, swap
  <= 2 GB. Defaults not changed (awaiting the user).
- [x] Group 1/f factors default (5522a61, user approved): aperture rates / median rate,
  median filtered over 300 s (scale_window_time), every mode. Tests 204 pass.
- [x] 1/f pixel sweep, G395H NRS2 (scratch onef_sweep.py, onef_sweep_summary.py; results
  validation/runs/onef-full/g395h/sweep_seg00?.npz, sweep_seg23.csv). Default factors and
  median templates; pixels inner <= d < inner + width from the trace centre (inner 2-10,
  width 1-12, all). Metrics: white rms (aperture 2), median rms of 32 spectroscopic bins, a
  chromatic injection (each bin's source counts scaled by +-0.3 (s_i - 1), alternating, zero
  white-light change; injected ramps corrected separately with their own templates; "kept"
  = fraction of it left), and the first-difference variance of the white light / sum of its
  pixels' (self-subtraction would push it below 1). Segs 2-3 (seg 1 to rerun: its run had
  NaN templates in the sort median and in the injection): white rms flat at 171 +- 1 for
  inner >= 4 and widths >= 4 (raw 818); spec rms 926-935; kept 0.976 (inner 2, width 4),
  0.989 (3, 4), 0.993 (4, 4), 0.998 (5, all), 0.999 (6, all), 0.9998 (9, all): pixels near
  the trace remove part of a chromatic signal (the current default ~3-8 rows: ~1%). Floor
  ratio 1.07-1.3 everywhere (no photon-noise removal). Choice: inner 6, all rows (170.8 ppm,
  kept 0.999).
- [x] 1/f pixel sweep, PRISM (segs 1-5; validation/runs/onef-full/prism/sweep_seg00?.npz,
  sweep_all.csv; inner 2-12, widths 1-12, all; apertures 10 and 2.5). Kept (chromatic
  injection): inner 2 all 0.965, 3 0.978, 4 0.986 (about the current 4-15), 5 0.991, 6
  0.995, 7 0.9984, 8 1.0000. White rms aperture 10 / 2.5 (all rows beyond inner): 810 / 599
  (2), 840 / 603 (4), 874 / 606 (6), 890 / 606 (7), 911 / 608 (8), 1012 / 617 (12); spectral
  bins +8% from inner 4 to 8. Floor ratios 2.5-4.5, rising with inner (no sign of
  photon-noise removal; the injection is the decisive metric). So the in-aperture rows'
  lower rms partly removes real chromatic signal. Rule kept >= 0.999: PRISM inner 8, all.
- [x] 1/f pixel sweep, SOSS (segs 1-4; soss/sweep_seg00?.npz, sweep_all.csv; inner 16-50 px,
  widths 4-32, all). The injection first scaled every pixel's counts (zodiacal light too);
  rerun with only the star's share (median / (median + background)); G395H seg 1 rerun too
  (NaN fix). SOSS: white rms flat 126-128 for inner >= 20; kept 0.991 (16, all), 0.9936
  (24), 0.9942 (27.5, the package's), 0.9962 (50); bins 460 -> 485 ppm from 16 to 50. The
  starlight in the 1/f pixels (PSF wings, other orders) keeps ~0.5% of a chromatic signal
  out at any distance in the subarray; a per-column fit of level + wing profile could
  separate them (not tried). SOSS keeps its pixels. G395H all segments: inner 6, all: 174.7
  ppm, kept 0.9992 (2: 177.2 / 0.9932; 3-8 like: 0.992).
- [x] Defaults (f6abbac): NIRSpec group 1/f pixels = all rows >= group_1f_inner_radius from
  the trace centre (new mode keys; G395H/M 6, PRISM 8; outer None); Stage 2 1/f pixels
  unchanged; SOSS unchanged. Tests 204 pass. G395M takes the G395H value untested.

## Linearity and the number of groups fitted, G395H HAT-P-14 b (2026-10-27)

User: does the transmission spectrum change with the number of groups fitted (3, half, all)
with the CRDS linearity and with the self correction, in the newest pipeline? (Hunch: the
group-number dependence seen in earlier work, e.g. Carter, May et al. 2024 arXiv:2407.13893,
is a non-linearity effect.) Scripts in validation/nl_groups/ (the earlier nl_*.py scratch
scripts were lost with their session; rebuilt): nl_groups_stage1.py (package Stage 1 per
chunk of integrations with the new group 1/f defaults; saves the corrected ramps before
linearity, dark subtracted, and fits the CRDS-linearized ramps with the first N groups, later
groups DO_NOT_USE), nl_groups_self.py (Chebyshev cubic self correction from the segment's
mean ramps, GLS; then the same N-group fits), nl_groups_stage2.py (package stage 2, box
radius 2, DQ masked; NRS2 tracing to column 1900), nl_groups_driver.sh, watchdog.sh,
nl_groups_spectrum.py (depths per 64-column bin, paired differences from light-curve
ratios), nl_groups_predict.py (noise-free depth factors with the self correction as truth).
NRS1 uncal re-downloaded. N = 3, 10, 20 (NGROUPS 20).
- [x] Test chunk (20 integrations, NRS2 seg1): rates n3/n20 in pixels > 100 DN/s: CRDS
  0.994-0.999, self 0.9998-1.0002.
- [x] First NRS2 pass (kept in validation/runs/nl-groups/nrs2_chunk_template): the N-group
  rate ratios step at the chunk boundaries (seg1, out of transit: 3 groups -507/+563/-309
  ppm, 10: -68/+61/-35, 20: -29/+44/-51 about a line). Cause: core.detector.
  group_difference_1f removes the column median of x_i - s_i T over the background pixels,
  and the template T (median over the integrations of the chunk here) holds their median
  1/f pattern m, so the corrected ramps keep s_i m: a flux-proportional offset constant over
  the template's integrations, different between chunks and with the groups fitted; steps
  between chunks that a baseline can only absorb where they hold out-of-transit data. The
  package builds one template from all the segments it is given (load.group_difference_1f
  passes ramps_per_segment; core stacks them), so there m is one global offset times s_i: a
  normalisation, no steps and no depth bias (chromatic mixing ~m/F, negligible); the steps
  only appear when segments (or chunks) are corrected separately. Fix (scripts only, NL_TEMPLATE_LEVEL=1 default in
  nl_groups_stage1.py; package unchanged): remove each template's own column median over the
  background pixels; then the levels remove the integration's 1/f fully and s_i times the
  column's median background light (proportional to the flux; no depth change). Seg1 chunk
  offsets at 3 groups -145/+62/-48 ppm (noise ~55), white rms 613 -> 597 ppm. Not general
  (user, 2026-10-27): with zodiacal light or trace wings in the background pixels (SOSS) it
  removes s_i x a non-transiting or chromatic level. Within one template m is degenerate with
  the column-constant part of the static scene; PCA or pixel weights cannot separate them,
  only more integrations or the group structure (scene grows with time, 1/f does not).
- [x] Self correction fitted per segment: self/CRDS level steps +500 ppm seg1 -> seg2 (as
  before); spectrum fits use one baseline factor per segment (+ common quadratic), for
  every variant.
- [x] Results, NRS2 and NRS1 segs 1-3 (validation/nl_groups/results/: spectrum_nrs?.npz,
  predicted_nrs?.npz, groups_g395h.png; 29 NRS2 / 24 NRS1 bins of 64 columns). White depths
  (ppm, 3/10/20 groups): NRS2 CRDS 7460/7591/7609, self 7447/7563/7571; NRS1 CRDS
  7419/7402/7381, self 7368/7337/7342. Paired self - CRDS (white): NRS2 -12.4/-28.0/-38.0
  (+-1), NRS1 -50.6/-64.6/-38.7 (+-1.3): CRDS too deep by 0.17/0.37/0.50% (NRS2) and
  0.69/0.88/0.53% (NRS1; not monotonic in N), wavelength dependent (NRS1 bins 2.9-3.7 um:
  ~-50/-65/-35 ppm). Noise-free prediction (self as truth, JWST ramp-fit weights): CRDS
  factors NRS2 1.0017/1.0035/1.0047, NRS1 1.0067/1.0085/1.0053; self 1.0000 (bins within
  +-0.0002). Measured - predicted per bin: NRS2 rms 3.6-4.9 ppm (chi2 27-37/29), NRS1
  7-11 ppm (chi2 47-141/24), correlation 0.76-0.86. Direct N differences (white, ppm):
  10 - 20 groups NRS2 CRDS -17.7, self -7.7 (+-22); NRS1 CRDS +21.2, self -4.7 (+-15);
  3 - 20 NRS2 -149 / -123 (+-72), NRS1 +38 / +26 (+-46): 3-group spectra are 3-4x noisier
  (bin errors 210-430 ppm), so only the paired self - CRDS resolves the linearity part.
  Conclusion: with CRDS the depth bias changes with the groups fitted by up to ~0.35% (~25
  ppm here, wavelength dependent); the self correction removes it (predicted < 0.02%).

## Self non-linearity correction in the package (2026-10-27)

User: an optional flag of detector_calibration, instead of the CRDS correction; user-given
Chebyshev coefficients; documented; joint fits of many visits (a 15-visit program).
- [x] src/core/linearity.py (no jwst imports): mean_ramp_sums (per-pixel group sums/counts;
  groups from the first flagged one on excluded, integrations deviating > nsigma robust sd
  excluded), fit_self_linearity (shared a2, a3 and top; zero point and slope per mean ramp;
  GLS read + Poisson; sets may have different groups; pixel blocks), SelfLinearity
  (correct with gain = h'(0), linear continuation outside [0, top], save/load .npz with the
  mean ramps and metadata; any npz with a2/a3/top maps). Same formulas as the study: on NRS2
  seg1 mean ramps the coefficients equal nl_groups_self.py's to 1e-16.
- [x] jwst.load.detector_calibration(self_linearity=False, self_linearity_coefficients=None),
  options in parameters['self_linearity'] (read_noise, gain, min_counts, min_ramps,
  min_groups, top_factor, nsigma, stop_after_fit; unknown or flag-less options raise). Suffix
  gains 'selflin'. fit_self_linearity() before the linearity step on all segments (saved
  ts_outputs/<first>_<suffix>self_linearity.npz, self.self_linearity_file; reused by later
  runs). Linearity step = CRDS step (flags, fallback for unfitted pixels) with the fitted
  pixels replaced by h(raw), gain = CRDS c1 (0.90-1.02 on NRS2, median 0.98); history entry.
  The group 1/f re-calibration from linearity on uses it. h is applied at the CRDS position
  (before dark_sub; the NRS2 dark is ~1 DN at the last group).
- [x] tests/test_self_linearity.py (7): fit/charge recovery (noise-free 1e-4; with Poisson +
  read noise and 400 integrations the per-pixel slope scatter is ~1% near 500 DN, < 0.5% >
  5000 DN), extensions, sums with jumps/saturation, joint visits (incl. missing groups),
  save/load, detector_calibration options, the step with stand-ins. Suite 211 passed, 13
  skipped. Real data (NRS2 seg1, 130 integrations, package flow incl. group 1/f): 10383/10384
  pixels, self/CRDS aperture sum 0.9937 (study 0.9932-0.9937), unfitted pixels identical to
  CRDS; 130 s, footprint 5.2 GB (CRDS 4.2 GB).
- [x] docs/guides/self-linearity.md (usage, formula, user coefficients, multi-visit recipe),
  API entry, NIRSpec guide line, CHANGELOG.

## WASP-39 b: NIRSpec PRISM vs NIRISS/SOSS with the self correction (2026-10-27/28)

User: replicate the WASP-39 b transmission spectrum with the self correction, planet
properties of Carter, May et al. 2024 (arXiv:2407.13893), compare SOSS and PRISM (PRISM
saturated); scratch old datasets/raw products/pipeline fits in validation; run sequentially;
no made-up data or results.
- [x] Paper (Table 1): P 4.0552842 d, a/R* 11.390, b 0.4498, i 87.7369, e 0; T0 PRISM
  2459771.335647, NIRISS 2459787.5567843 (BJD TDB). Spectroscopic fits: orbit fixed,
  quadratic LD fixed from ExoTiC-LD ([M/H] 0, Teff 5512, logg 4.7), linear baseline. PRISM
  saturates the brightest pixel at ~0.63-2.06 um, as early as group 2 of 5; they excluded
  PRISM < 2 um from the joint fit; offsets PRISM - SOSS -10 +- 27 ppm off saturation.
  ExoTiC-LD is not installed: q1, q2 fitted per bin (both modes alike).
- [x] Cleanup (user-authorized): validation/data emptied (HAT-P-14 NRS1/NRS2/SOSS uncal,
  PRISM 3969, MIRI: 20 GB) and every *.fits and > 5 MB *.npy under validation/runs (12 GB);
  plots, json/csv and npz results kept. Disk 8 -> 39 GB.
- [x] Data: ERS 1366 obs 4 (PRISM, jw01366004001_04101_00001, NRS1, 4 segments, 21500
  integrations x 5 groups, SUB512, 1.131 s) and obs 1 (SOSS, jw01366001001_04101_00001,
  4 segments, 5.1 GB). Brightest PRISM raw ramp 30383/48704/62542/64468/64471 DN (A/D
  saturated from group 4).
- [x] Scripts validation/wasp39/: wasp39_stage1.py (package Stage 1 per chunk of 1/3 of a
  segment; 'fit' = detector_calibration(self_linearity, stop_after_fit); group 1/f template
  of every chunk aligned to the first chunk's: column median over background pixels of the
  difference removed, mode-agnostic), wasp39_combine_fit.py (one exposure fit from the chunk
  mean ramps), wasp39_stage2.py (package stage 2 per segment, traces of the first CRDS
  segment reused by all), wasp39_spectrum.py, wasp39_prism.sh, watchdog.sh.
- [x] PRISM self fit (21500 integrations): 2196/2197 pixels with 5 groups fitted; pixels that
  lose groups to saturation (49 with 4, 115 with 3, 93 with 2 groups, columns 63-138) keep the
  CRDS correction: a per-pixel cubic needs >= 5 groups (min_groups).
- [x] Upstream bug: AssignWcsStep fails on PRISM with jwst 3.0.0 / stdatamodels 6.0.0 /
  astropy 7.2.2 (Rotation3DToGWA.evaluate takes angles[0] of a 1-D parameter array). Patched in
  wasp39_stage2.py only (angles accepted 1-D or 2-D); wavelengths agree with the STScI
  x1dints (CAL_VER 3.0.0, jwst_1584) to 2e-4 um median, 1.7e-3 um max (413 columns).
- [x] First CRDS pass: white light alternated by +-1.2% between integrations: pixels reaching
  saturation after group 0 in some integrations had one-group ramps, suppressed by default
  (suppress_one_group=True), zeroed in stage 2 (columns 139-140 flux 99k vs 11k). Rerun with
  parameters['ramp_fit']['suppress_one_group'] = False: columns 139-140 rms 0.56%, white (box)
  0.04% per integration. First-pass spectra kept in prism/first_pass_suppress_one_group/.
- [x] Stage 2 masking: rates fitted from the unsaturated groups keep the SATURATED flag, and
  mask_dq zeroed them in the integrations where the pixel saturates (same flips); the
  SATURATED bit is cleared before stage 2 (other flags still masked). PRISM CRDS seg1 white
  379 ppm per integration, chunk steps +31/-53 ppm (noise ~31). First 1000 integrations
  (settling ramp, +280-590 ppm) excluded from the PRISM fits.
- [x] PRISM white depths (0.04 um bins 0.60-5.34, q1/q2 free, linear baseline): CRDS 21319 +-
  15, self 20969 +- 15 ppm; paired self - CRDS -342.7 +- 2.7 ppm: by range 0.6-1.0 -330, 1.0-
  1.5 -322, 1.5-2.06 -257, 2.06-2.8 -82, 2.8-4.0 -175, 4.0-5.3 -93 ppm (+-0.3-0.9). The 1.862 um
  bin (columns 139-140, pixels saturating in some integrations): CRDS 24734 +- 271, self 20834
  +- 52 (neighbours ~21200-21500).
- [x] SOSS: self fit 117611/117611 pixels (9 groups, none saturated); chunk templates aligned
  (2.68 DN rms). Box extraction keeps order 1 only to 2.13 um (orders overlap beyond, traces
  20-40 px apart, order 2 ~7% of order 1), so the joint (deblended) polynomial optimal
  extraction is used: order 1 0.852-2.828 um, white rms 98 ppm; optimal/box 0.993 in isolated
  columns. White depths order 1: CRDS 21219 +- 15, self 21164 +- 16 (paired -55.6 +- 0.9); order
  2: 20986 / 20982 (paired -5.4 +- 1.4).
- [x] PRISM - SOSS (common bins; SOSS order 2 0.60-0.84, order 1 0.88-2.84;
  validation/wasp39/results/prism_vs_soss.{png,json}): < 2.06 um (35 bins) CRDS-CRDS mean +100
  +- 12, rms 790, chi2 2093; self-self -254 +- 12, rms 608, chi2 2141. 2.06-2.84 um (20 bins)
  CRDS-CRDS +213 +- 33, rms 202, chi2 36; self-self +117 +- 33, rms 175, chi2 22. The self
  correction does not fix the saturated range: the same deep PRISM dips (0.94, 1.06, 1.3 um,
  to -2000 ppm) remain with both; their brightest pixels (257, with 2-4 unsaturated groups)
  cannot be fitted per pixel and keep CRDS; one-group rates of pixels saturating after group
  0 are used. Above saturation the agreement improves (chi2 36 -> 22).

## WASP-39 b PRISM follow-ups: saturated cores masked; a shared correction (2026-10-28)

User: do the follow-ups (mask the saturated cores in the extraction; one correction shared by
all pixels, so that the early-saturating pixels can be corrected too).
- [x] Mask (wasp39_saturation_mask.py): 628 pixels saturate in some integration, 270 in > 0.1%
  of them (the trace core, columns 63-140, <= 5 per column; the rest are cosmic-ray
  saturations). 'core' = those 270, 'grow1' = also +-1 row (426). Static: DO_NOT_USE in every
  integration (wasp39_stage2.py mask argument), zeroed in the box extraction.
- [x] PRISM - SOSS self, < 2.06 um (35 bins): self+core -56 +- 19 ppm, rms 410, chi2 379;
  self+grow1 +18 +- 23, rms 411, chi2 181 (unmasked self: -254, 608, 2141). The deep dips are
  gone. CRDS+core +2522, rms 2224, chi2 13413; CRDS+grow1 +772, rms 785, chi2 1236: CRDS
  mis-corrects the core's neighbours, which then carry the columns' flux.
- [x] Neighbours of saturating pixels (5-20 kDN): CRDS-corrected mean ramps accelerate,
  (h4-h3)/(h1-h0) median 1.28 (rms 0.21) vs 1.02 for other pixels at the same counts: charge
  spilled from the saturated neighbours (not non-linearity); the per-pixel self fits absorb it.
- [x] Shared correction (wasp39_global_fit.py, counts alone, one top 52748 DN, z/b per pixel,
  groups unsaturated in all integrations, 2352 pixels): a2 0.0639, a3 0.0144; insensitive to the
  minimum counts (0.060-0.064) and shared group offsets unstable, so not used. It does not
  describe pixels: on 79 bright 5-group pixels corrected (h4-h3)/(h1-h0) rms 0.033 (per pixel
  0.0012, CRDS 0.050); CRDS + a shared residual, same 0.033. 'hybrid' (per-pixel where fitted,
  shared for the 258 others above 500 DN) through stage 1/2: PRISM - SOSS < 2.06 um +804 ppm,
  rms 1946, chi2 9048 (worse than CRDS); white rms 628 ppm (self 463).
- Results: validation/wasp39/results/prism_followups{,_all}.{png,json}, prism_spectrum_*.npz,
  prism_global_linearity.npz, saturation_mask_*.npy, prism_global_fit.log.
- [x] Figures (user request): results/spectrum_prism_soss.png (wasp39_final_figure.py: SOSS self
  orders 1+2 and PRISM self_grow1 with PRISM - SOSS; < 2.06 um +18 +- 23 ppm, chi2 181/34;
  2.06-2.84 um +118 +- 33, chi2 22/19) and results/pixels_self_vs_crds.png
  (wasp39_pixels_figure.py: mean count and self/CRDS rate maps of columns 55-150, local gains,
  ramp increments of a core neighbour (13,122; 7.1 kDN), a bright pixel > 2 px from the core
  (15,143; 46.9 kDN) and a halo pixel (19,105; 1.4 kDN), and (h4-h3)/(h1-h0) for all 5-group
  pixels). Raw ramps of the neighbours and of a halo of pixels up to ~7 rows from the
  early-saturating core (columns ~90-125) accelerate (halo pixel at 1.4 kDN: last increment
  +12%), which no count-dependent non-linearity explains; CRDS keeps it (neighbours median
  1.21), self removes it (1.001) and lowers those rates by 4-10%.

## WASP-39 b PRISM precision (2026-10-28)

User: the PRISM transmission spectrum has very low precision; fix that.
- [x] Diagnosis (box r10, free LD): depth errors 170/64/115/275 ppm (0.6-2.06/2.06-3/3-4/4-5.34
  um). Light-curve scatter up to 2.4x photon (gain 1.41) and 1.5x the pipeline errors in the red
  (read + residual 1/f of 21 rows); white in time, uncorrelated between bins (no common mode).
  Free LD +25% on the errors; beta 1.0-1.2.
- [x] Package optimal extraction fails with the static mask ('profile rejection removed an entire
  column', after ~50 min). wasp39_optimal.py: fixed-profile Horne extraction (median-frame P,
  MAD per-pixel V, same weights throughout). Better in the masked range (0.90) and the red (0.80),
  worse at 1.9-2.8 um (bright, fixed profile).
- [x] Per-bin choice by point-to-point noise on segment 1 (wasp39_select.py; candidates box r10,
  r6, r4, r3, optimal): opt in 29/37 saturated-range bins, r3 in 78/81 above. Noise 0.90/0.92/
  0.80/0.62 of r10. Fixed LD from 0.2 um bins (wasp39_spectrum.py --ld), SOSS the same.
- [x] Depth errors 128/48/74/138 ppm (ratio 0.69 overall); scatter 1.18/1.21/1.40x photon above
  2.06 um. PRISM - SOSS (fixed LD both) < 2.06 um +12 +- 18, rms 342 (was 411), chi2 232/34;
  2.06-2.84 +144 +- 26, chi2 30/19. results/spectrum_prism_soss_precise.png, prism_precision.*,
  prism_spectrum_best{,_ld,_wide}.npz, soss_spectrum_self_{ld,wide}_order?.npz,
  prism_extraction_choice.json.

## WASP-39 b PRISM: self non-linearity up to the actual full well (2026-10-28)

User: CRDS saturation is where the CRDS linearity stops fitting, not full well; fit the
non-linearity of those pixels up to the actual full well with higher-degree polynomials
instead of masking them; show ramps with the fits.
- [x] wasp39_fullwell_ramps.py: mean raw ramps of segment 1 (5200 integrations, all groups, no
  DQ, outliers rejected) minus superbias. Actual full well ~55.5 kDN above bias in every pixel
  (raw plateau 61-64.5 kDN); CRDS thresholds of those pixels 46-54 kDN. Only row 15 (the trace
  peak) fills (columns 68-134, at group 2 or 3). Of the 270 masked core pixels, 165 never
  cross the CRDS threshold in the mean ramp; 46 cross it without filling.
- [x] Charge moves to the neighbours as a pixel fills (rows 14/16 ramps steepen, row 15
  flattens, even at 15 kDN in columns that never fill), and once a pixel is full its charge
  spills up to ~5 rows and ~10 columns (along row 15 too). Fits only work with the groups
  after any pixel within 6 rows / 10 columns is full removed; then no clean group is above
  the CRDS threshold (0 of 38 groups between threshold and full well).
- [x] wasp39_fullwell_fit.py (held-out columns): per-pixel cubic chi2/dof 7.4/28/3.0 (rows
  14/15/16); row 15 needs a degree-4 term: per-pixel a2, a3 + row-shared a4 7.6 (6.4 with
  a5); per-pixel a2 + row-shared a3, a4 13.9 (0.07% of the rate); no gain above degree 4-5.
  Shared-only curves fail (row 14 1380, row 15 185, row 16 165): ramp shape depends on the
  pixel. results/fullwell_ramps.png, fullwell_fit.{json,npz,log}.

## WASP-39 b PRISM: group cut instead of masking (2026-10-28/29)

User: keep the saturated core, cut groups before the spill ("This is the way").
- [x] wasp39_truncation.py: groups kept per pixel (before any pixel within 6 rows / 10 columns
  is full; 1168 pixels, columns 58-144, 2/3/4 groups: 637/391/140), CRDS saturation skipped
  (wasp39_stage1.py 7th argument). Degree-4 self correction of the cut pixels
  (wasp39_quartic.py, SelfLinearity subclass; the package cubic cannot follow it: local gain
  off by up to 35%).
- [x] Degree-4 version: errors 128 -> 48 ppm below 2.06 um, but the 2-group columns are 150-920
  ppm too deep (PRISM - SOSS +319 +- 10). Per-pixel depths from raw groups 0-1 (scratch test,
  background rows subtracted): rows 14/16 2-3k ppm too deep (charge from the peak depends on
  its flux); column sums conserve it with classical corrections only.
- [x] CRDS for the cut pixels, self elsewhere (trunccrds): +32 +- 10, rms 235, chi2 528/36.
  Bad-pixel flags (TELEGRAPH, OTHER_BAD_PIXEL, UNRELIABLE_*) of (16,106), (14,129) dropped them
  and broke the conservation: kept in the cut region (WASP39_KEEP_BAD in wasp39_stage2.py and
  wasp39_optimal.py): +63 +- 10, rms 170, chi2 333/36; errors 47 ppm. 0.08 um bins: rms 117
  (masked 272), median error 45 (92). results/spectrum_prism_soss_groupcut.png.
- Deleted regenerable rates: hybrid, crds, trunc (degree-4) variants.

## WASP-39 b PRISM: joint fit of all integrations vs mean ramp (2026-10-29)

User: fit all integrations of a pixel simultaneously (flux varies between integrations), vs the
mean ramp with the zero point fixed (reset one group before group 0; corrected 5-group ramps
cross zero at -0.99 +- 0.01 groups).
- [x] wasp39_joint_fit.py (raw groups - superbias - background rows; reset noise 27.9 DN, read
  7.2 DN). Flux spread here: transit 2.1%, long-term trend 0.04-0.17% (by band).
- [x] Test 1 (99 pixels with 5 groups > 15 kDN cut to k groups; depth - 5-group depth): 2 groups,
  degree 2: mean -318 rms 469, joint -317 rms 469 (identical); joint degree 3/4 +5590/-20097
  (not constrained); zero free fails. 3 groups degree 3: mean +3 rms 301, joint +15 rms 302.
- [x] Test 2 (columns 88-126, 2 groups): degree 2 column sum 21089 (mean) / 21102 (joint), row 15
  18895 (too shallow); degree >= 3 joint unusable. results/prism_joint_fit.json.

## WASP-39 b PRISM: charge-sharing model prototype (2026-10-29)

User: model charge sharing with the 8 neighbours together with the non-linearity.
- [x] wasp39_charge_sharing.py: Q = g(x) (classical, shared Chebyshev, g(0) = 0 at the reset),
  increments = lambda_p + sum_q kappa_d m_pq (Qbar_q - Qbar_p)/S (antisymmetric: conserves
  charge), exchange from first-pass CRDS charges/rates; linear; lambda (and optionally a2) per
  pixel profiled. Out-of-transit median ramps of the groups kept; even columns fit, odd test.
- [x] chi2/dof (test): shared degree 3 6395 -> + symmetric kernel 2222 -> + up/down and
  charge-dependent kernel 1305 -> + per-pixel a2 191. Cutting columns 145-200 to 2 groups:
  depth change -544 (no kernel) vs +39 (kernel).
- [x] Same estimator for all (earlier 'reference' depths mixed estimators): columns 150-189 package
  self 22268, CRDS 22328, models 22327-22507. Per 0.04 um bin vs SOSS (scatter after the mean,
  0.86-1.70 um, 2-group columns): CRDS cut 309, shared degree 4 + up/down kernel 224; per-pixel
  a2 unstable with 2 groups (592 to 27000); 1.70-2.06 um: 99 (pixel a2 deg 4) to 140.
  wasp39_charge_sharing_bins.py, results/prism_charge_sharing.json.

User: study the exchange coefficients per pixel (similar charge -> similar kappa?); maps of the
linear/quadratic terms and of the exchange coefficients.
- [x] wasp39_exchange_maps.py: kappa_pq = f_o(pair charge) (o = row/column/diagonal, polynomial
  degree 0-2) + (delta_p + delta_q)/2 (per-pixel, ridge sigma), conserving; optional drift.
  Test: fit seg 1 out of transit, predict seg 4 (only lambda refitted). chi2/dof seg4:
  no exchange 816 -> constant kappa 133 -> kappa(c) deg 1 94 -> deg 2 75 (best; drift 91).
  Per-pixel delta (with per-pixel a2): 3-5 group pixels improve (34 -> 19 at 5 groups) but the
  2-group pixels and the depths break (bins - SOSS rms 1351-8012 ppm); row-neighbour deltas are
  prior-only everywhere. Shared a2 + per-pixel delta: 387 at best (exchange cannot replace a2).
  Bins - SOSS rms 0.86-1.70 um not improved by any (247 no exchange, 239-265 smooth kappa).
- Quadratic term per row (c2/c1 x 1e4, 5 groups): CRDS +0.05 uniform; self, no exchange:
  row 15 +0.01, 14 0.00, 13 -0.03, 16 -0.07 (ramps accelerate: charge arriving); with kappa(c)
  rows 13/16 flip to +0.24/+0.19: the exchange overshoots and a2 compensates, so the wings do
  not become CRDS-like. Faint row 18 -1.4, reproducible seg 1/4: unexplained (zero point?).
  Figures results/prism_exchange_{none,pixel_a2,shared_a2}_{maps,charge}.png.

User: no groups cut; degree-4 Chebyshev per pixel with coefficients a GP over position, charge
migration (all 8 neighbours) with coefficients a GP over position and charge level.
- [x] wasp39_gp_charge_model.py: Hilbert-space GPs (sines; prior = spectral density), fixed
  effects A_j and B_o,n c^n, lambda profiled; 5772 parameters; hyperparameters by coordinate
  search on held-out pixels (1 in 5, segment 1). Optional passes driving the exchange with
  lambda of the previous pass; 'kept' option fits only the groups of wasp39_truncation.py.
- All 5 groups, pass 1: held-out 13040, seg4 from seg1: 5-group pixels 134, cut pixels 4354
  (no migration: 502001); rows 13-16 of the filled columns at ~100-250 sigma, row 18 ~90.
  Bins - SOSS rms 3559 ppm (CRDS cut: 309). Passes 2-4 (lambda rates) worse, no convergence.
  kappa fields of order +-1, both signs: absorbing misfit, not physical.
- Kept groups: held-out 106, seg4 from seg1 86 (5 groups 43, cut 183): comparable to per-pixel
  a2 + kappa(c) (75; 34). Bins rms: GP + GP 491, GP no migration 325, shared + kappa(c) 208,
  CRDS cut 309. Ramp chi2 and depth scatter do not rank the models alike.
  Figures results/prism_gp_charge_{all,kept}_maps.png.

User: add the overflow term (all groups) and re-run.
- [x] wasp39_gp_charge_model.py: overflow g_(off, l): a fraction s(x) (piecewise linear in counts,
  knots 45-57 kDN) of the arriving charge (lambda of the previous pass; CRDS group 0 first)
  leaves a pixel for offsets up to 5 rows x 10 columns, s = sum_off g (linear, conserving;
  prior std 1). Exchange back on CRDS rates. Knots option (5th argument).
- Pass 1 (knots 45-57): held-out 18154 (no overflow, same hyperparameters: 34920); seg4 from
  seg1 cut pixels 2771 (8592); bins - SOSS rms 7973 / 4073 ppm (no overflow 5150 / 343;
  CRDS cut 309 / 137). Fitted s: 45k -0.02, 50k 0.11, 53k 0.27, 55k 0.32, 57k 0.17 (not -> 1).
  Passes 2-3: in-sample better (seg1 fit 758), held-out 25557-27204, s turns negative, depths
  5549 / 2953. Knots 53-57 only: held-out 25384, bins 7815 / 2127; s -0.03, 0.02, -0.21.
  Overflow without migration: s 0.30-0.71 (rises toward 1 but fits far worse).
  5-group pixels reach at most 43.3 kDN out of transit, so the 45 kDN knot does not touch
  them: the 1.70-2.06 um degradation is not that knot.

User: constrained overflow (s monotonic 0 -> 1, spill >= 0) and product form by alternating
solves; look for physical models in the literature (group cut is unphysical: photons keep
arriving and moving).
- Literature: Hirata & Choi 2020 (PASP 132, 014501; BFE as effective-area change
  A = A0[1 + sum a Q], sum a = 0 conserves charge), Plazas et al. 2018 (H2RG BFE: depletion
  region shrinks with accumulated charge), Zengilowski et al. 2021 (JATIS 7, 026002: blooming,
  a saturated H2RG pixel shares > 60% of its photocurrent with neighbours), Gasman et al. 2026
  (arXiv 2607.29438, METIS: migration set by charge relative to well depth, mostly direct
  neighbours), Goudfrooij et al. 2024 (PASP 136, 014503: JWST charge_migration step flags
  groups above 25k ADU in NIRISS: a group cut).
- Model-free (wasp39_blooming_figure.py, results/prism_blooming_conservation.png): columns
  100-115, row 15 stops collecting by group 3; rows 14/16 gain ~220k DN/group of its ~434k;
  the column sum (rows 9-21) drops to 0.75 of group 0 (0.94 where nothing fills): ~60-70% of
  the blocked charge is collected by neighbours, the rest is not seen.
- [x] wasp39_blooming_model.py: own collection lambda (1 - s), incoming sum_off c_off
  lambda_q s_q with c >= 0, eta = sum c <= 1; s 'fill' (time fraction full, no parameters)
  or 'knots' (monotonic in counts minus each pixel's full well, sigma >= 0, sum 1);
  alternating bounded QPs with the GP block solved analytically (Schur complement).
  GP hyperparameters of the previous search (row length 0.5 px): eta 0.10-0.15 (fill / knots),
  seg4 cut pixels 6286 / 12740, bins rms 14608 / 4879 (none: 8592; 5150). The flexible
  per-row non-linearity absorbs the spill. Smooth fields (4 rows, 20-40 columns): eta
  0.43-0.46, closer to the data, but chi2 5000-50000 and bins rms 4300-18600 ppm. Knots s
  reaches ~0.65 already 2 kDN below full well: degenerate with classical non-linearity.

User: break the non-linearity / migration degeneracy with PRISM TSOs of other brightness
(programs of nespinoza/jwhighlights f2/documents/Cycle{1,2,3}.csv), keeping only compact ramps.
- validation/prism_multi/prism_levels.py (+ _fetch.sh): seg001 of each candidate, first 300
  integrations, superbias + background rows. Peak DN in group 0 / last group (all peak at
  columns ~105-108, row 15): HATS-72 (5924 o10, J 10.42, 3 groups) 34.5k / 57.6k; WASP-39
  28.8k / 57.8k; PH2 (3235 o1, J 11.50, 6 groups) 14.0k / 57.6k; TOI-3714 (3171 o13, J 11.74,
  4 groups) 10.9k / 39k; Kepler-51 (2454 o1, J 13.56, 17 groups) ~1.8k per group / ~34k.
  Row 14 column 125 is a hot pixel in all.
- [x] prism_reduce_ramps.py: CRDS superbias/mask/saturation, background rows, crop rows 8-23 x
  columns 16-335, median per 20 integrations (all groups). Reproduces joint_cube.npy exactly
  on WASP-39 seg001 (max |diff| 0 DN); 36 MB per segment.
- [x] prism_reduce_all.sh: all 23 segments (WASP-39 4, HATS-72 4, PH2 2 x 4, Kepler-51 4,
  TOI-3714 o13 3), one download at a time; 856 MB of compact ramps in validation/runs/prism_multi.
- [x] prism_response_figure.py (results/prism_multi_response.{png,json}): linear rate per pixel =
  Kepler-51 increments 1-3 (its increment 0 has superbias residuals of 10-90 DN) x per-column
  ratio of column sums (rows 9-22; 24 bad pixels out: CRDS masks + hot row 14 column 125, not
  in the masks); ratio scatter 0.9-1.7% around a 5-column running median.
  - Row 15 gain vs charge and the column-sum gain vs row-15 charge are one curve for all five
    targets (0.06x to 1.2x the WASP-39 rate, G/K/M stars): column sum 0.911 / 0.901 / 0.906 at
    30k (Kepler-51 / TOI-3714 / PH2), 0.87 / 0.866 / 0.845 at 37-43k (WASP-39 / PH2 / HATS-72).
    Non-linearity depends on accumulated charge, not on rate, to ~1-2%.
  - Per-row deficits: below full well ~85-90% of the row-15 deficit is not recorded anywhere
    (classical), 10-15% shows up in rows 14/16; near full well (WASP-39 51k) about half of the
    blocked charge goes to rows 14/16, and to row 13 once row 14 fills (cascade).
  - Trace offsets (PH2 centroid 14.86 vs 14.76-14.77) change the split of rate between rows
    14/16 (PH2 row 14 0.78, row 16 1.25 at group 0): a per-dataset profile is needed. TOI-3714
    row 17 at 1-2 kDN is 1.2-1.5 for some pixels: not understood yet.
  - Near full well PH2 stays above WASP-39/HATS-72 in row 15 (0.6 vs 0.35 at 49k), but their
    groups span 2-3x wider charge intervals: needs the model (group-integrated), not a claim.
- [x] prism_pixel_curve.py (results/prism_multi_pixel_r15_c{107,75}.png): recorded vs linear
  counts of one pixel, all datasets: one curve to ~1% (PH2 2-3% high: trace offset).
- [~] prism_joint_model.py (results/prism_multi_joint_model.json): per-pixel g (degree 4,
  g'(0) = 1) + shared knee near full well + flux-driven exchange kappa_o(c) + blooming of full
  pixels (data fill fraction, c_off >= 0) + per-dataset lambda and group-0 bias; full pixels'
  own plateau intervals left out (their photons enter as blooming). chi2/n_eq (FLOOR 1e-3):
  - all five: Kepler-51 24, TOI-3714 9, PH2 55, WASP-39 141, HATS-72 53 (g only: 91 / 41 / 156
    / 554 / 90); eta 0.39.
  - held out (model from the other four; vs CRDS linearity; vs g fitted to it alone):
    Kepler-51 75 / 41 / 13; TOI-3714 10 / 37 / 2.3; PH2 107 / 1393 / 17; WASP-39 1363 / 8218 /
    146; HATS-72 92 / 2810 / 0.3. Beats CRDS by 4-30x except Kepler-51 (worse).
  - WASP-39 b depths, bins - SOSS rms (0.86-1.70 / 1.70-2.06 um): model from the other four
    4731 / 1238 ppm; from all five 4943 / 1915; CRDS + group cut 219 / 116. FAILS.
  - Cause found (row 16 columns 119-121, row 15 columns 129-131): the blooming onset is a step
    in the data fill fraction (source crosses full well - 300 DN); in transit the source fills
    slightly later, so the incoming charge of a group jumps 0 <-> ~1200 DN between the states
    and lambda_in / lambda_out shift by ~10%. Fitting lambda per state amplifies any model error.
    Fixed before this: groups used in transit = those of out of transit; g'(0) = 1 (lambda and g
    scale were degenerate); priors for knee knots / spill offsets no data reach.
- [~] prism_forward_model.py (results/prism_multi_forward_map.json; JAX 0.4.38 + NumPyro 0.16.1
  + Optax 0.2.4 installed in the env): charge integrated in midpoint steps (<= 2.5 kDN each),
  collection falling linearly to 0 over the last W of the well (a logistic lets full pixels
  creep ~W per group), blooming c = eta x simplex, exchange kappa >= 0 (negative = unstable
  anti-diffusion), read-out R_p(Q) cubic, bias per pixel/dataset, in transit lambda_out
  (1 - delta_bin): depths are model parameters. L-BFGS MAP, 2000 steps (40 min), floor 1e-3 +
  1 DN fixed (free per-dataset floors grew to 3-15% and left delta unconstrained):
  chi2/obs Kepler-51 52, TOI-3714 235, PH2 983, HATS-72 3261, WASP-39 out/in 3731/3520 (linear
  joint model: 24 / 9 / 55 / 53 / 141); still decreasing. bins - SOSS rms 11297 / 7293 ppm.
  eta 0.91, kappa_v -> 0: blooming takes over the vertical exchange (degenerate); residuals
  in rows 13/14/16 and in group 0 (bright datasets); Kepler-51 bright pixels 4% off late.
  Fixed on the way: CRDS c0 offset (crds(0) != 0) had biased the start by ~80 DN/group.
  NUTS not run: no point sampling a model that does not fit.
- [~] Same, columns 100-112 only (bins 1.08-1.28 um), per-pixel cubic read-out, first-read
  offset tau per exposure (|tau| < 0.5), starting rates from the first clean increment (the
  median of later ones is inflated by blooming next to full pixels: 14.8k vs 3.8k DN/group in
  row 16), kappa 0.001, blooming shares started on rows +-1. Gradient ~70 ms for all six
  datasets; the cost is the sequential sub-steps, not the region size (whole region ~ same).
  MAP 1500 steps: chi2/obs Kepler-51 49, TOI-3714 121, PH2 590, HATS-72 2689, WASP-39 out/in
  869/708; eta 0.92 (model-free: about half), tau -0.07..0.04. Depths 14-28k ppm per bin vs
  SOSS ~21k: model - SOSS rms 4314 ppm; CRDS + group cut on the same columns 140 ppm.
  NUTS not run.
- [x] Write-up of the forward model (doc/prism_forward_model.pdf, 58bd8d0).
- User decision (2026-10-29): no in-transit data in the detector fit ((1 - delta) is risky at
  contacts); read noise and gain measured from the data; no f = 1e-3 floor; no blooming;
  exchange = per-pixel fractions f_h, f_v, f_d of the photocurrent shared with neighbours
  (charge conserved) plus a fraction f_ghost never recorded.
- [x] prism_noise.py (1046305): photon transfer of raw integrations processed as the compact
  ramps, consecutive-integration differences, first 3 principal components removed (pointing
  jitter across the dispersion correlates bright pixels +0.35 along rows, -0.17 across; after
  removal +0.03, IPC-like). WASP-39 b seg001 (ints 1000-5400) / Kepler-51 b seg001 (0-2600):
  read noise 7.07 / 7.06 DN; var/m at Q < 2 kDN 0.71 / 0.72 (g ~1.39-1.41: the literature
  values 7.2 / 1.41 were fine). var/m falls with charge: WASP-39 0.665 (10-15k), 0.60
  (20-40k), 0.52 (40-50k); Kepler-51 ~0.70 to 20k, 0.63 at 25-30k: more suppression at the
  higher rate at the same charge (not a pure read-out curve; charge-dependent feedback such
  as sharing grows with the increment). Lost charge (thinning) alone would keep 1/g.
- Out-of-transit windows from white-light curves (prism_share_model.OOT). Found: PH2 04102
  starts in transit (egress ~14000) and loses the target after ~20200 (flux ~3%); the earlier
  joint/forward fits used medians over everything (median robust, but not clean).
- [~] prism_share_model.py: the user's model (sharing b_o1 u + b_o2 u^2 per pixel, ghost cubic
  from CRDS 1 - 1/crds' plus full-well clip, recorded = Q + bias), empirical per-pixel
  increment covariance from consecutive block differences (no floor), OOT only (6 datasets,
  PH2 exposures separate); depths afterwards from the WASP-39 flat-bottom median with the
  detector fixed (lambda, bias free). Columns 100-112 running (3000 steps).
  Result (columns 100-112): L-BFGS (3000 steps, 7 min) did not converge (gradients ~1e6 on
  b, tau, W, F); switched to Levenberg-Marquardt (exact forward Jacobian, 6 s/iteration),
  which stops after 5 iterations (no improving step) with some b -> 1e11 (pixels that hand all
  their photocurrent to neighbours through the T > 1 normalisation). Empirical noise of the
  medians ~0.4 DN per increment. At the start (CRDS ghost, b = 0.01) median |residual| is
  1-3 DN (Kepler-51) to 15-70 DN (WASP-39); chi2 is dominated by pixels next to full ones:
  91% (WASP-39), 63% (HATS-72) of chi2 from pixels reaching 45k; worst residuals in row 14
  in the group where row 15 fills: +4.6 kDN (PH2), +9.8 kDN (HATS-72) - the charge a full
  pixel cannot hold appears in rows +-1 within one group. Sharing growing as u, u^2 cannot
  switch on at the knee, so LM sacrifices every other pixel (median residuals rise to
  60-190 DN). Depths (detector fixed, flat bottom): 18.7-20.0k vs SOSS 21k, rms 445 ppm
  (cut 109) - not meaningful with this fit. Waiting for the user's decision.
- [~] Option 1 (user, 2026-10-29): full-well spill added to the sharing model. What a full pixel
  cannot hold (own photocurrent + what blooms into it) is split by one global simplex: row -1,
  row +1, horizontal, diagonal, lost (fixed point, 3 rounds, so charge cascades). b prior
  tightened (b_log ~ N(0, 1.5)). Columns 100-112, LM 145 iterations (46 min): chi2 1.35e8 ->
  2.07e7 (no spill: 2e9). chi2/obs Kepler-51 40, TOI-3714 197, PH2 2814/1233, WASP-39 14491,
  HATS-72 9813 (noise ~0.4 DN: typical residuals ~2.5 DN faint to ~50 DN bright). Spill split
  row-1 0.185, row+1 0.193, h 0.167, d 0.182, lost 0.274; W 1615; tau within +-0.01. Some
  pixels still have b ~ 5-50 (they hand on all their photocurrent).
  Depths (detector fixed; flat-bottom median; only fitted pixels): row 15 alone - SOSS rms
  1087 ppm (cut on row 15: 240); rows 10-20: 6942 (cut 114). Row 15's per-pixel depths are
  20-27k (right); rows 14 and 16 (full pixels that also receive spill) give -5k to 55k (one
  152k): their own rate and the spill they receive are degenerate. Waiting for the user.
- [~] Walls (user, 2026-10-30): a full pixel refuses all that reaches it (own photocurrent,
  spill, shared charge) and hands it on with the spill split; incoming flow solved exactly
  each evaluation (dense solve, custom_linear_solve; conservation 1e-16; earlier 3-round
  iteration leaked up to 9%). All arriving charge gets the same wall factor and
  kept/shared/lost split. Global full well F + 600 DN per pixel; sharing f = 1 - exp(-poly).
  A "continue straight past the wall" variant was dropped (runs along the saturated row,
  one round per pixel crossed, ~8 h fit). Columns 100-112, LM 153 iterations (48 min):
  chi2 2.70e6 (previous spill model 2.07e7). chi2/obs Kepler-51 29, TOI-3714 127, PH2 891 /
  390, WASP-39 996, HATS-72 1009. F = 55410 (pixel rms 292), W 1755; split row-1 0.076,
  row+1 0.071, h 0.615, d 0.149, lost 0.089 (horizontal dominates: inside the saturated row the
  spill walks along it before reaching rows 14/16). Row 13 now over-predicted late in
  WASP-39/HATS-72 (column 106: model 24k vs data 18k). Depths (A, detector fixed): bins
  22.6-25.4k, model - SOSS rms 919 ppm (was 6942), mean +2638 (cut 109 / +1625). Per-pixel
  depths ~19-26k in most pixels; rows 14/16 still scatter 17-47k; row 13 next to full row 14
  low (-3 to 5k).
- [~] Is the horizontal spill (w_h 0.615) real? (user doubts: horizontal neighbours of a
  full pixel are full too; charge should go across rows.)
  - Destinations in the fitted model: of a unit refused by row 15, rows 14/16 keep ~0.3 each,
    row 13 0.02-0.16, lost 0.30-0.49, window edge <= 0.02, mean column offset ~1. The h share
    is hops along the full row 15 before exiting vertically; each hop loses w_lost, so the
    effective loss grows with the cluster.
  - Data: no pixel isolates horizontal transport (HATS-72 columns 119/120 past the saturated
    stretch are themselves full by group 2; PH2 row 15 is full over 98-112 in the last
    group). Vertical spill is unmistakable (row 16 col 119: 2.3x / 1.9x linear in WASP-39 /
    HATS-72; PH2 rows 14/16 last increment 1.4-2.1x the previous).
  - Refit with w_h = 0 (prism_share_model.py arg 'h'; share_walls_noh): chi2 7.94e6 vs 2.70e6
    (3x worse; rows 16/13/14 worst), depths rms 3983. Split row+-1 0.22 each, d 0.26, lost
    0.30. Signed residuals last group: without h, rows 14/16 over-predicted by 600-1000 DN
    and row 15 under-predicted by ~200 DN (WASP-39, HATS-72); with h these are ~100 DN.
    So the h channel stands in for (a) a nearly full row-15 pixel still collecting some of
    what is refused (hops between partly full pixels in the knee) and (b) a loss that grows
    as the neighbourhood fills; not for transport along the dispersion.
  - User ruling: horizontal spill stays in the model; add terms instead.
- [~] Smooth knee (8616bc3): s = 0 below Q_on, Kumaraswamy 1 - (1 - x^a)^b of
  x = (Q - Q_on)/(F_p - Q_on), Q_on free in 15k..F (Goudfrooij et al. 2023 NIRISS: charge
  migration from ~20-25 kADU); spill weighted toward neighbours with room (0.01 + 1 - s).
  - Cold starts, 250 LM iterations, cols 100-112: start Q_on 22k stalls at iteration 5
    (chi2 ~2.8e9, no improving step); start 53.5k reaches 3.96e6 (still falling, worse than
    walls 2.70e6): Q_on 49.7k, a 5.96, b 1.00 (bound), i.e. refusal still concentrated in the
    last ~3 kDN; split row-1 0.14, row+1 0.14, h 0.36, d 0.15, lost 0.21; depths rms 2981.
  - Warm start from the walls fit (Q_on = F - W, a = b = 1): room weighting alone raises
    WASP-39 chi2/obs from ~1.2e3 to 4.8e5 (spill redirected). Running 200 iterations each:
    knee only (ROOM0 1e6, share_kneewarm_room1e6) then knee + room (share_kneewarm_room0.01).
  - Knee only, warm (share_kneewarm_room1e6, 200 it): chi2+prior ~2.11e6 (walls 2.70e6);
    chi2/obs K51 34, TOI 124, PH2 681/298, W39 709, H72 835 (walls 29/127/891/390/996/1009).
    Q_on 52.9k, a 1.74, b 1.00 (bound): refusal starts ~2.5 kDN below F = 55417 (rms 266),
    curve concave-up. Split row-1 0.09, row+1 0.08, h 0.55, d 0.18, lost 0.10. In-transit
    chi2/obs 239 (walls 348); depths rms 1219 vs SOSS (walls 919), mean +2663; bins 22.1-25.8k.
  - Knee + room (ROOM0 0.01), warm: started 3.9e8, stuck ~3.34e7 at it 61 (mu 1e4); stopped.
    Room-weighted spill rejected.
- [~] Q_on profile (prism_share_model.py arg 10 = fixed Q_on; shape a, b started where the
  refusal curve best matches the free fit): Q_on 20k / 30k / 40k, warm from
  share_kneewarm_room1e6, 120 it, running in parallel (share_qfix*).
- Where the depth offset comes from (knee fit; walls fit is the same): rows 10-12 and 17-20
  (Q < 6k, detector effects negligible) give pixel depths ~17-29k, row sums 19-25k;
  row 15 (60% of the flux, full) 22.9k; row 14 (23%) 27.8k, row 16 (7%) 24.9k, row 13 10.6k
  (columns 102-103, 107 near 0-9k). All rows 23.7k; the excess sits in rows 13/14/16, i.e.
  the charge moved in and out of the partly full neighbours of row 15 is mis-assigned in
  transit: row 13 keeps too much, row 14 too little relative to the model.
  - Results (120 it each): chi2+prior 1.630e6 (20k, still falling 2e-3/it), 1.513e6 (30k),
    1.499e6 (40k, converged); free knee fit 2.11e6, walls 2.70e6. chi2/obs (K51, TOI, PH2a/b,
    W39, H72) 30k: 37, 104, 433/188, 616, 486. a = 33.5 / 21.1 / 13.0, b = 1: the three
    refusal curves are the same: s = 1% at ~51k, 10% at ~53k, 27% at 54k, 68% at 55k, i.e.
    s ~ exp(-(F - Q)/L), L ~ 1.1-1.2 kDN. Q_on is not identifiable (degenerate with a); the
    free fit (Q_on 52.9k) was stuck with a later, sharper knee. Depths not fixed: rms 2.1-2.3k
    ppm, mean +2.1-2.2k (in-transit chi2/obs ~250).
- Speed / accuracy (f5b357e): block Jacobian (each dataset differentiated only w.r.t.
  detector, tau and its own lambda/bias): identical, 15 s vs 34 s. Checkpoint {prefix}_ckpt.npz
  every iteration (restart with it as the warm start, Q_on arg '-').
  RK2 at STEP_DN 2500 was NOT converged: whitened residual change vs 156 DN steps
  6.8 / 4.6 / 8.9 / 17.2 (PH2a, PH2b, WASP-39, HATS-72); 1250: 3.5/2.2/1.6/6.5; 625:
  0.7/0.5/0.3/1.2; 312: <= 0.2 (the 20-step cap had hidden it for WASP-39/HATS-72). All fits
  so far partly absorbed integration error. Now STEP_DN 625, cap 100 (Jacobian 71 s; 312 DN:
  141 s). Refit share_fine_q30000 (Q_on 30k fixed = exponential tail, warm from qfix30000,
  150 it, running).
  - share_fine_q30000 (625 DN steps, 150 it): chi2+prior 1.292e6 (coarse-step fit 1.51e6);
    chi2/obs K51 38, TOI 93, PH2 384/167, W39 530, H72 318; a 20.8 (same exponential tail),
    split row-1 0.11, row+1 0.11, h 0.44, d 0.22, lost 0.13; in-transit chi2/obs 234.
  - DEPTH REFERENCE CORRECTION: 1 - sum lambda_in/sum lambda_out on the flat bottom is NOT
    (Rp/Rs)^2: limb darkening makes it deeper by I(mu)/<I> ~1.09 (SOSS q1, q2, b = 0.45
    assumed): SOSS flat-bottom equivalent 22.75-23.2k vs cut 22.5-22.9k (agree to ~300 ppm).
    The "+2-2.7k vs SOSS" offsets quoted before were mostly this. Model - cut (same
    definition): walls mean +1013 / rms 1366; knee +1037 / 1630; qfix30k +580 / 2168;
    fine +387 / 2597 (bins alternate +-3k). Remaining problem: bin-to-bin scatter (2-3
    columns per bin), not a global offset. Row sums (fine fit): rows 13 15.3k, 14 27.9k,
    15 23.8k, 16 4.5k; all rows 23.0k.
- [x] Option B (prism_share_depth_column.py): detector of share_fine_q30000 fixed, flat bottom,
  lambda_in = lambda_out (1 - delta_column), bias + tau free. In-transit chi2/obs 261 (free
  per-pixel lambda: 234; 13 depths instead of 160 rates). Bins: model - cut mean +526, rms
  1260 (free per-pixel: +387 / 2597); model - SOSS flat bottom (x I(mu)/<I>, b 0.45) +237 /
  1152. Errors from curvature x chi2/obs: ~0.8-1.2k ppm per bin, 1.5-2.1k per column; the
  scatter is consistent with them (chi2 ~10 for 6 bins vs cut). Precision limited by the
  model's misfit of the ramps (chi2/obs ~260 in transit, 530 out of transit for WASP-39).
- [x] Real-life reduction test (17f1572: prism_share_correct.py, prism_share_lightcurves.py).
  Detector share_fine_q30000 applied to every WASP-39 integration (21500, columns 100-112):
  light per integration = lambda_out x s_column + dy shift (linear LS about anchors 1.0 / 0.989
  / 0.978, then exact model), corrected = data - [model - lambda t]; ~1.5 h for 4 segments in
  parallel. Then tso_jump_flags (window 51) + fit_ramps, rows 10-20 summed per column.
  - Fitted s per column std ~0.01, resid rms per integration ~95 DN.
  - Jump flags: corrected 1093, raw 1068 (not inflated by the correction).
  - Flat-bottom depths (bins 1.08-1.28): corrected 22878, 22748, 24598, 22259, 21310, 23156
    (errors from scatter 40-115 ppm); corrected - cut +156 / rms 926; - SOSS flat -164 / 963.
    All 13 columns together: 22684 (cut ~22690). Uncorrected with CRDS-saturation flags:
    -15k mean, rms 18.5k (unusable: the full pixels' groups are dropped but the charge they
    spilled into the neighbours is not).
  - Per column: rms ~1.8k about the cut (19.4k-24.9k) while the cut is smooth (22.5-23.0k):
    the column-to-column scatter is systematic (~20x the photon errors), the white depth is
    right. Same pattern as option B (per-column rms ~1.3k). Limit: the model's in-transit
    misfit of charge between columns.
  - Products: validation/runs/prism_multi/correct/ (~180 MB, not committed).
- [x] Model changes 1 + 2 (8420f4e, 1aee768): PRISM_REFUSAL=exp (s = exp(-(F_p - Q)/L)) and
  PRISM_HALO=1 (fraction eta of the lost spill lands on the other pixels, exp(-r) profile with
  lengths along rows / columns). Diagnosis (prism_share_residuals.py): faint rows 3-6 from the
  core had a late-group excess of 2-6% of their light only in saturating targets.
  - exp alone (share_exp, stopped at 10 it): 1.281e6 vs knee 1.292e6; L ~1.2 kDN.
  - exp + halo (share_exp_halo, 40 + 60 it): chi2 + prior 0.941e6 (-27%); chi2/obs K51 41,
    TOI 78, PH2 302/131, W39 316, H72 189; L 1152 DN; eta 0.064 of w_lost (0.137); halo
    lengths 1.42 rows, 0.09 columns (across rows only). Faint-row excess -> ~0; core rows
    13-16 unchanged (300-1700 chi2/obs) and now dominate.
  - Option B: rms per column vs cut 1507 -> 1448; bins model - cut +526/1260 -> +293/1129;
    in-transit chi2/obs 261 -> 249.
  - Full reduction (correct_halo/): bins corrected - cut +156/926 -> -21/643 ppm; - SOSS flat
    -340/748; per column rms vs cut 1705 -> 1517. The per-column pattern is nearly the same
    with both models (102 high, 103 low, 107-109 low, 110 high): set by the core-row misfit
    (full pixels carry no direct information, so their corrected rate is the assumed light).
  - Figures: runs/prism_multi/diag/before_after_fit.png, before_after_pipeline.png
    (prism_share_before_after.py, prism_share_compare.py).

## 2026-11-02/03: more data, CRDS limit, multi-start, identifiability, time dependence

- [x] 11 more SUB512 PRISM TSOs (training 16 datasets incl. TRAPPIST-1 x4), then 5 bright ones
  (WASP-6, WASP-19 x2, TOI-4010 obs 2-3; PRISM_DATASETS=bright). Count-only response holds to
  ~1e-3 (prism_count_only_test.py, prism_long_vs_short.py). Hot pixels (14,125), (21,130),
  (9,257): mask them.
- [x] CRDS linearity provenance: SUB512 uses jwst_nirspec_linearity_0024, a window-mode ground
  file (one DCL exposure, 38.5 K, ~2x gain rescaled, c1 0.96, c0 81 DN), not a cutout of the
  full-frame 0022; 0024 ~ 0022 at 2.06x the counts. Long SUB512 ramps prefer 0024 (bow
  ~2e-3 vs 5e-3) (prism_crds_linearity_files.py). Use it as a guide only.
- [x] Reduced problem + multi-start (prism_share_reduced.py): one valley. Stage 2 (full, 80
  it, from the 7-column solution): chi2 + prior 5.71e6; chi2/obs W39 735, H72 360, TOI4010
  2231, others 4-325. Non-linearity drifted 3-5% below CRDS per pixel.
- [x] Fisher degeneracy at stage 2 (prism_share_degeneracy.py): non-linearity vs sharing
  correlated -0.84 (bright pixels; |r| > 0.9 for half at 40k); sd inflated 25x by the
  trade-off; with the chi2/obs scaling the drift is within ~3%: not a measurement.
- [x] Global shape shift (PRISM_GSHAPE, stretch + shared terms): stretch ~0.94, shared terms
  large; stopped (a stretch is not the answer). Stage 3 (global shape + per-pixel e_g) running.
- [x] Model-free depths: time stretch (prism_time_stretch.py) and per-column response from all
  datasets (prism_column_response.py; offsets per dataset, tied for one visit). Unsaturated
  bins agree with the cut; saturated bins scatter 620-680 ppm about a smooth trend vs the
  cut's 131 ppm, with or without the bright visits. Trace centroid differs between visits
  (TOI-4010 13.3-14.1, WASP-19b 16.2, WASP-103 16.7 vs 14.75-14.89 for the rest).
- [x] Extraction bug: the in-transit fit held the padding ring at the out-of-transit light
  (~900 ppm bias in a noiseless injection); fixed (ring takes each dataset's own light map).
  Injection now recovers to 1 ppm; with the out-of-transit misfit added, 413 ppm rms
  (prism_share_injection.py). Real stage-2 depths (tied): 1235 ppm rms vs SOSS.
- [x] Offsets vs time (prism_offset_vs_time.py): faint-pixel intercept drifts -1 DN over the
  WASP-39 visit, linear (in-transit midway): ~15 ppm effect; free in-transit offsets of
  bright pixels (up to 132 DN) were absorbing misfit.
- [x] Visit-long slopes (Alam et al. 2026) in our 21 visits (prism_column_trends.py,
  prism_slopes_vs_wavelength.py, prism_settling.py):
  - Slope depends on flux: ~-300 ppm/hr at 1e3 DN (brightest pixel, first group) to ~0..+200
    in saturating bins. Saturated band (0.9-1.5 um) minus 1.85-2.4 um: ~0 for visits that
    never saturate, +90..+330 ppm/hr for 13 of 17 saturating visits.
  - Extra dip at 2.8-3.3 um at fixed flux (-500..-900 vs -200 at 2 um), in all visits.
  - Exponential + line: settling tau 0.2-0.6 h for 10 visits, A ~ +500-950 ppm (white),
    line -100..-250 ppm/hr. Per bin: A and s fall with flux (A 1400 -> 360 ppm, s -260 -> -21
    ppm/hr from faint to saturating bins).
- [x] Misfit by charge state (prism_share_misfit_classes.py), stage 2: spill hand-off (pixel
  < 40k beside a full one) chi2/obs ~3600-3900, 37% of chi2 from 3% of observations; quiet
  pixels at 1-5k DN/group, groups 2+: ~900 (wing migration: faint pixels in bright-star visits
  have rising increments, +1-3%). CRDS SUB512 dark ruled out (+-1 DN).
- [x] Stage 4 (global sharing + global shape + per-pixel e_g and full well, from the
  global-shape fit): stalled at 1.143e7 after 21 it (2x stage 2); every class ~2.5x worse.
- [x] Charge gained above/below unsaturated cores (prism_share_vertical_gain.py), five
  non-saturating visits, both fits: data put 7-10% of the core's loss into row +1, fits
  13-14%; fits under-predict the core's loss by 6-35%; the row -1 / row +1 ratio is right
  (no asymmetry needed); rows +-2 gain 1-12 DN (model ~0). Fitted global law: horizontal
  sharing ~0 (unidentifiable: neighbours in a row are equally bright), vertical purely
  quadratic (2.8% at 30k, 7.7% at 50k): the bright visits want the share near full well, the
  quadratic carries it down to 30k where TOI-3714 says it is too much.
- [x] Stage 5: stage 4 + a global u^6 sharing term (PRISM_SHARE_POW=6): 9.99e6 at 9 it.
- [x] Ramp slope vs counts (prism_rate_vs_charge.py): the core row's d ln(increment)/dx follows
  one curve in all visits (charge only, no rate dependence); data -0.007/kDN below 20k, fits
  (stages 5, 6) -0.0035..-0.004; neighbours' increments rise (+0.005 row 6, +0.02-0.04 row 8),
  fits flat. CRDS 0024 predicts -0.006 for all rows, 0022 -0.0035: reading = own
  non-linearity ~0022 plus linear (brighter-fatter) sharing ~0.0035/kDN to rows +-1.
- [x] Stage 6 (stage 5 with the linear sharing seeded at b1_v = 0.12): bad start (1.6e9),
  recovered to 7.93e6 at 40 it (runs/prism_multi/reduced/stage6_lin.npz); pulled b1_v back to 0.02; g_shape shared terms large
  (-15, +21), stretch 0.84.
- [x] Profile of b1_v (prism_share_profile.py, cols 105-108, all else refitted, 65 it):
  b1 0.021: 1.347e6; 0.074: 1.509e6 (stalled); 0.20: 1.33e7 at 25 it. With 0.074 the
  non-saturating visits and WASP-39/WASP-103 fit better (Kepler-51 31 vs 46, TOI-3984 70 vs
  101, Kepler-167 149 vs 254, WASP-39 1070 vs 1186, WASP-103 330 vs 440); the most saturated
  get worse (HATS-72 842 vs 577, Teegarden 1359 vs 739, TRAPPIST-1a 400 vs 240). Linear
  sharing is wanted before saturation but the current law gets it wrong once cores fill.
- [x] Progress report PDF (validation/prism_multi/doc/report/prism_progress_report.pdf):
  start, current model and fits, misfit, proposed difference-driven sharing; data-only
  observed vs linear counts for all 17 visits (prism_count_vs_linear.py all).
- [x] Bug: CRDS 0022 (full frame) row of SUB512 row 0 is 958, not 959 (offset scan:
  correlation of pixel deviations with 0024 0.415 at 958, ~0.01 elsewhere). Fixed in
  prism_crds_chebyshev.py, prism_report_figures.py; the model uses 0024 only (correct).
- [x] Which non-linearity terms differ between pixels (prism_crds_chebyshev.py, 5105 pixels;
  prism_pixel_slope_repeat.py, our ramps):
  - CRDS curves are quartics: 3 independent per-pixel shapes; PC1 86%.
  - A pixel's deviation repeats between 0024 and 0022 only at high charge: r 0.03-0.10 below
    20 kDN, 0.28-0.44 at 30-55k. The shared part is 88% one shape (hook: ~0 below 10k, ~0.01
    in f_g at 55k).
  - Our core-row ramp slopes (Kepler-167, TOI-3984, TOI-3714): low charge (3-20k) halves
    r 0.2-0.37, between visits 0.3-0.47, with CRDS 0.02-0.2; high (20-40k) halves 0.80-0.94,
    visits 0.68-0.79, CRDS 0.36-0.54 (0022 best); pixel sd ~0.0004/kDN.
  - So: low-charge non-linearity one global curve; per-pixel freedom only in the hook.
- [ ] Hook model (prism_share_hook.py): stage 2 (per-pixel sharing) with f_g = mean CRDS 0024
  curve + 6 global Chebyshev terms + per-pixel hook amplitude (first shared CRDS mode, 0.01
  per unit, prior N(0, 1.5), mean 0; 6754 parameters vs 7548). Stage-2 per-pixel f_g spread
  is 0.10 rms (the degeneracy); projected start 5.64e7. Running 40 it from
  share_stage2_fit.npz (runs/prism_multi/reduced/hook1.log). Check afterwards:
  prism_share_hook_check.py (fitted amplitudes vs CRDS 0024/0022 projections; in this window
  the two CRDS files agree at only r 0.15 over 75 pixels above 30k).
- [x] Hook model stopped at 40 it (7.90e6): hook amplitudes sd 14 (prior 1.5), no correlation
  with CRDS (r 0.05/0.06), largest in wing rows peaking 12-30 kDN: the term absorbed the wing
  misfit, not a hook. Stopped (with its resume and a hook-off run) for the redesign.
- [x] Redesign, per the user: fit with a robust loss (Huber, ~absolute error); compare models by
  predictive error on held-out integrations (PRISM_SPLIT=train/val: 30% of each visit's blocks,
  chunks 2, 5, 8 of every ten) and on visits left out.
- [x] Static map feasibility test (prism_static_map.py), the 5 visits that never saturate:
  linear charge per read, conserving pair transfers A_o(Q_p, Q_q) (free 2-D Bernstein,
  h, v, d, 2-row, 2-col), one global non-linearity (CRDS 0024 mean + 5 terms); 1750
  parameters, ~2 s per iteration (vs ~6 min). Train chi2/obs 2.4-9.8 (median |white| 0.8-1.3);
  the hook fit (17 visits) had 4-253 on these visits.
  Prediction (light and bias from reads below 10 kDN only, the rest predicted), median
  |error|/increment of the predicted reads:
  | visit | held-out integrations | non-linearity only | visit left out |
  | Kepler-51 | 0.48% | 1.88% | |
  | TOI-3714 | 0.25% | 0.82% | |
  | WD 0145 | 0.90% | 2.17% | |
  | TOI-3984 | 0.13% | 0.45% | 0.27% |
  | Kepler-167 | 0.14% | 0.34% | 0.21% |
  Training integrations give the same errors as held-out ones (no overfitting). A visit left
  out is predicted ~2x worse than held-out integrations of a fitted visit. (Its early reads
  first looked bad, chi2/obs 86: the light/bias fit was capped at 30 iterations, unconverged;
  at 200 they fit at 4.1 (TOI-3984), 7.5 (Kepler-167).)
- [x] Smoothness prior on the transfer laws (STATIC_SMOOTH = sd of 2nd differences of the
  Bernstein coefficients), leave TOI-3984 out: off 0.263%, sd 3 0.167%, 1 0.226%, 0.3 0.229%,
  0.1 0.231% (predicted reads); sd 10 0.22%. Kepler-167 left out: off 0.213%, 10 0.157%,
  3 0.150%, 1 0.126%. Adopted sd 3 (best sum): left-out visits then 0.15-0.17% vs 0.13-0.14%
  for held-out integrations of fitted visits.
- [x] Static map with saturation (STATIC_SAT=1, prism_static_map.py), all 17 visits, train
  split, warm from the non-saturating fit, STATIC_SMOOTH=3: ~30 s/it, converged at 73 it.
  Misfit by class (prism_misfit_abs.py; median |miss|/increment, static vs stage 6):
  quiet groups 2+ 1-5k 0.46% vs 0.77%, own 20-40k no full neighbour 0.58% vs 0.68%: better;
  next to full pixels much worse: own < 20k 2.2% vs 1.5%, 20-40k 3.3% vs 0.62%, 40-50k
  1.6% vs 0.9%; full pixels 15% vs 5.6%. The crude spill (no halo, instant split by room)
  is the weak part. (prism_misfit_abs.py needs PRISM_REFUSAL/HALO/... set explicitly: M is
  imported before the other scripts set their defaults.)

## 2026-11-04: co-architect brainstorm (cloude_brainstorming.md)

User: review everything done on non-linearity + charge migration + BFE, write top models, experiments
and costs in a report; do not execute; say so if current setups can't get there. No detector fits run.
About 30 short read-only checks in validation/prism_multi/brainstorm/ (run_all.sh, logs in
runs/prism_multi/brainstorm/logs). Main findings, all on existing data plus small downloads:
- [x] Depth is the local ramp slope at each read (X_out - X_in = d t X'(t)); explains the depth map
  per row and group (Figure 1). Absolute fit does not rank response: reads before hand-off, static
  map median |z| 2.1 but response chi2/obs 31, depth rms 1645; stage 6: 7.2, 5.3, 82; stage 2: 7.8,
  2.7, 73. All reads, differential estimator (y = X_out - X_in against the fit's response): stage 2
  1385, stage 6 603 (first stage 6 depths), static 3185 ppm vs SOSS (6 bins, columns 100-112).
- [x] In-flight lamp ramps in our mode: NRS_LAMP SUB512 PRISM NRSRAPID, FLAT5 110 groups x 10 (6647,
  9275, 12554), FLAT4 2 groups x 500 (1123, 1486, 4458, 6647, 9275, 12554); rows 8-21 lit nearly
  uniformly. Own slope about -0.006/kDN (0024-like above 10 kDN, no extra curvature below); epochs
  agree to < 1e-3; FLAT4 at up to 25 kDN/group agrees to 0.4% (0024 1%, 0022 3.7%). The progress
  report's "own curve ~0022 plus linear sharing" reading is wrong.
- [x] Slit edge as a sharing experiment: S_p = Q_p - (a/4) sum_q (Q_p^2 - Q_q^2), a = (2.10 +- 0.16)e-6
  per DN between rows, two-row term consistent with 0. With 0024 mean + this a, nothing fitted to stars:
  bright-pixel response 1.002, 0.996, 1.012, 1.000, 1.016 per read before hand-off, WASP-39.
- [x] Linearised column sums (lamp curve) have constant rate to 0.1-0.3% in 10 visits until a pixel
  fills, then drop; Ross 458C (300 groups, 0.3 kDN/group, peak columns 106-109) shows the knee resolved
  and conserved to 0.8%, reaching 53.3 kDN (no plateau).
- [x] Simplest estimator (linearise, sum rows, reset as zero point, stop at first fill): flat-bottom
  WASP-39 rms 78-131 ppm per 0.04 um bin at noise 82-160, vs slopes-only cut 214-261 at 180-190.
  Pipeline cut (full light curves, slopes only) 154-183 about a cubic at expected 61.
- [x] Gains in photon terms: zero point 1.13-1.45 (HATS-72 2.34); further from all reads: TRAPPIST-1
  1.03-1.12, WASP-39 1.16-1.40.
- [x] Failed: model-free slopes per pixel, stretch of the column sum, one-parameter loss after fill
  (700-2000 ppm). Plateau independent of rate (-8 DN per e-fold). Hot pixel (21,130): 0.57% per
  horizontal neighbour. Jitter mode +-0.5% in rows 14/16 per block.
- Verdict in the report: current setups won't reach tens of ppm; test the conservation estimator first
  (E1, E2), keep physics in the lamp curve and sharing law, treat reads after a fill as separate research
  and ask for longer lamp ramps (E19). Nothing has been run on TRAPPIST-1 depths yet.

## 2026-11-04 overnight: laptop experiments from cloude_brainstorming.md (user asleep)

Results also in the report's new section "Overnight results". Scripts: validation/prism_multi/brainstorm/e*.py,
prism_colsum_lc.py, prism_reduce_means.py, prism_reduce_sums.py, prism_onelaw.py; logs runs/prism_multi/brainstorm/logs.
- [x] E1 WASP-39 full light curves, linearised column sum, reset as zero point, per-column slope factor kappa, hot pixel
  replaced by its row neighbours, zero drift removed, clipped-mean blocks. Against SOSS fitted in 0.01 um bins and put at the
  PRISM resolution (makes little difference): 0.04 um bins about a cubic 74-82 ppm (err 40-46, expected with SOSS 49-53);
  pipeline cut 154-183 (expected 61). 0.2 um bins rms 17-29 ppm, expected 21-23; pipeline 74. Read limit 50-53 kDN. Slopes-only
  column sum 142-154. Same offset to SOSS in saturated and unsaturated bands (about +100-140 and +180).
- [x] E3 read consistency without truth, 15 visits: deep transits within 0.2-0.6% of depth in most (WASP-39, WASP-6, WASP-19,
  TOI-3714, HATS-72 -0.4%, TOI-3984 +0.5%), LP 791-18 up to 3%; band chi2 high in TOI-3714.
- [x] E4 FLAT4 stable 2022-2026 to ~0.1%; joint FLAT5+FLAT4 curve fits stars worse than FLAT5 alone: FLAT5 stays. FLAT4 at 1.0-1.3 um
  0.1-0.7% below the curve: possible wavelength or horizontal-gradient effect.
- [x] E5 slit edge a vs wavelength stable 2.0-2.5e-6 at 1.4-2.8 um (1.2 +- 0.5 at 1.1-1.4); fast lamp 1.2-1.6. Hot pixels in dark rows:
  coupling 0.68 +- 0.11% h, 0.58 +- 0.12% v, 0.07% d.
- [x] E6 noise covariance: nearest row 0.61, column 0.64, diagonal 0.24-0.30 (1e-6/DN), two away ~0: isotropic; effective 1-D 1.15, half
  the slow slit edge, consistent with the fast edge (sub-pixel light at an edge may explain the rest).
- [x] E7 jitter: column sum responds ~100x less than a row before a fill; leaks after a fill (+0.008-0.0135). E12: no far-field pedestal
  beyond 10 columns above ~0.5% of 25-30 DN/group; 5+ rows off filled columns rise 1-3% at the last read.
- [x] E8 pixel matched filter: no noise gain, scatter 206+ vs 75; stop rule met.
- [x] Survey: PG 1057+719 (4497, 250 groups, 0.5 kDN/group, 5 dither positions) passes full well slowly; corrected the report. LAWD 87,
  SNAP-2, GD 153, C26202 reach the knee; TYC 4433 fills early. E9: before a fill own rate + rows +-1 gain = 0.985-0.999; after: own ~0, rows
  +-1 together ~0.77 of the light, rows +-2 ~0.03, ~20% lost, steady for 70 groups.
- [x] E10 one law (capture strength falling to zero at full well, hop h, recombination beta), fitted to PG 1057 alone (h 0.010-0.026,
  beta 0.002-0.009, Q_F 70-75k, gamma 0.9-1.7) reproduces own, +-1, +-2 from 36 to 54 kDN; WASP-39 absolute fit finds the same numbers, so no
  rate dependence, but response after a fill still 10-30% per pixel (depth rms 600-3000). Not usable for depths; stop rule met. E11
  empirical slope vs t/t_f: 6-7% scatter, noise 2%, need 1%: stop rule met. Horizontal spill at stretch ends: inconclusive.
- [x] E2 all 27 TRAPPIST-1 visits as column sums (131 MB): 48 transits; b 14 (one period to 0.3 min), e 18 (10 min), d 6, g 2, h 2, named by depth and duration. Saturated
  band minus neighbours b -72 +- 20, e -12 +- 14, d +61 +- 28, h +36 +- 34, g -64 +- 57 ppm: no common break. Paired 53 kDN minus 30 kDN limit +30 to +40 ppm (control 1-9).
  Event scatter in the saturated band ~200 ppm at noise ~70, control 60-80 at 50-65, unchanged by read limit: probably the star, not shown. Detector test only: limb darkening
  fixed, nominal period, quadratic baseline, 20-integration blocks. Also a zero-level drift of ~1-3 DN/pixel over a visit, removed from all reads.
- High-priority list for the new machine: cloude_brainstorming.md, "Overnight results".

## 2026-11-04: TRAPPIST-1 fits and the blue scatter (plan items 1-2)

- [x] prism_trappist.py: flux cache, events, shape per planet, limb darkening per band (q1 0.70 at 0.75 um to 0.20 at 3.9 um), per-visit wavelengths (shifts up to 5 columns, confirmed by the plain flux peak). 40 of 48 transits clean. White depths b 7445, e 4953, d 3787, h 3446 ppm. The blue rise was mostly the old fixed limb darkening.
- [x] Scatter: same ppm for b and e, no same-visit correlation in the blue, no colour or trace correlation. Fake transits with no planet show it: 1.0-1.32 um 65-73 ppm in WASP-103, Kepler-167, Teegarden; 84-497 ppm in TRAPPIST-1 by program. Attributed to slow stellar variability (inference). Repeatability chi2/dof near or below 1 with it included.
- [x] Step past 1.32 um: survives reads < 30 kDN and stays at one wavelength across shifted visits: not the detector.
- Open: shifted visits deeper at 1.06-1.1 um (~2 sigma); saturated minus 1.64-3 um +50-75 ppm; same-visit correlation at 3-4.2 um; noise model in place of an added error.

## 2026-11-04: WASP-39 per-column excess

- [x] Excess about 100 ppm per column, independent between columns (lag-1 +0.07, falls as 1/sqrt(n): 19 ppm at 12 columns), steady in odd/even blocks: not charge exchange between columns.
- [x] Slope factor is real (177 ppm without, 121 with; repeats between visits r 0.72-0.87). Close to noise with 3 reads (73 vs 61), worst with 2 reads (142 vs 64); 4-5 reads also above noise (108-110).
- [x] Not fixed by per-pixel lamp curves (lamp reaches ~16 kDN there), other visits' pattern, or a lower read limit. Fine pattern from WASP-19: small gain, 157 to 135 ppm in 16 columns.
- Open: origin, whether it scales with depth, lamp request E19. Decision with the user.
- [x] FLAT4 follow-up: per-pixel curves in columns 105-121 give 140 to 127 ppm (noise 61); columns 121-180 unusable at 53 kDN (reason not established). Two-read excess mostly shared with WASP-6 (~105 of ~127 ppm). TOI-4010 (two good visits) shows no pattern: ratio -0.05 (95% -0.25 to +0.20), so not fixed in ppm; fractional or specific to those G-star systems. Should not limit TRAPPIST-1. toi4010c fit fails.

## 2026-11-04: WASP-39 b juliet spectra

- [x] wasp39_juliet.py: PRISM 94 bins and SOSS 56 bins, all fits succeeded, dynesty dynamic, free LD, exponential + GP, jitter. 0.86-2.06 um: mean -26 +- 15 ppm, scatter 82 vs expected 80, chi2 27.6/28. Errors grew (68 vs 42 ppm for PRISM), scatter unchanged. Below 0.86 um: +132 +- 37 ppm, unexplained.

## 2026-11-04: WASP-39 b against published spectra

- [x] 0.86-2.06 um in 0.12 um bins against SOSS: this work 52 ppm (chi2 11.8/9), Rustamkulov reductions 93-160 (37-129/9); the comparison favours this work (shared model and line profile).
- [x] 2.8-4 um: this work 116-301 ppm shallower than the four published PRISM spectra. Lamp and CRDS curves agree after the slope factor (rms 39 ppm); CRDS raw follows the published shape, factor ~1.009. Hypothesis: published red inflated up to ~1%. But G395H and NIRCam are also 140-305 ppm deeper at 3.2-3.6 um, so this work may be low there. Open.
- [x] u1, u2 (Coulombe et al.) rerun, all 150 bins: red depths change -10 to -38 ppm (median per band), opposite to closing the gap. 3.2-3.6 um would need u1+u2 ~0.06 against 0.22 +- 0.04. Limb darkening parametrisation does not explain the 2.8-4 um offset in these 0.04 um fits. Next: CRDS curve through juliet, one level per mode.

## 2026-11-05: published PRISM light curves with our juliet model

- [x] 474 fits (Rustamkulov x4, Carter), same blocks, bins, weights, model. Red gap persists: +147 to +307 ppm at 2.8-3.6 um except Tiberius lower at 3.6+. So it is in the light curves, not the fit. 0.86-2.06 um against SOSS: this work chi2 27.6/28, others 72.6-93.5/28. Next: CRDS curve through juliet.
- [x] CRDS 0024 mean curve through the same juliet model. No factor: lands on FIREFLy, Eureka, T-shirt within -79 to +21 ppm at 2.5-4.34 um. With factor: returns to the lamp spectrum (rms 18 ppm per bin at 2.8-4 um). Against SOSS 0.86-2.06 um: chi2 111.5/28 no factor, 40.4/28 with, lamp 27.6/28. Published red level consistent with about 1% too deep; which files they used not checked. Decision with the user: G395H with our pipeline.

## 2026-11-05: plain-language summary

- [x] validation/prism_multi/doc/wasp39_prism_summary.pdf for general JWST users: method, slope factor, shared curve against per-pixel, fit, comparisons, what is and isn't known. Rebuild: wasp39_summary_figs.py, then wasp39_summary_report.py.

## 2026-11-06: zero point and pipeline ramp fit

- [x] 282 juliet fits. 0.86-2.06 um chi2/28 against SOSS: per-pixel limit 13319; free intercept or stcal with column limit, no factor ~147; with factor ~43; zero point + factor 27.6. Algorithm hardly matters; factor largest gain; limit per column required. Red offset unaffected. Summary PDF updated.

## 2026-11-06: groups past the limit

- [x] Tested: higher limits with the factor fail (chi2/28 33541 at 56 kDN, 86779 at 70); response learned from similar columns fails (23610), column scatter 5-10%; response doesn't repeat in WASP-6. Best case with a perfect response: noise ratio ~0.6-0.8 for WASP-39 in the saturated band (upper bound), ~0.84 at best for TRAPPIST-1. Not recoverable with current data.

## 2026-11-06: back to a per-pixel model

- [x] Slope factor pattern is carried by the brightest pixel (share 1.03, r 0.98 between stars). Zero map ruled out. Row 15 pixels well covered by 18 visits; rows 14, 16 not at high charge. Core curves from 12 other stars agree between disjoint sets (r 0.77-0.89); on held-out WASP-39 factor pattern 0.80 to 0.48%, no-factor scatter 177 to 158 ppm, with factor 121 to 108 (noise 65). Partial. Proposed differentiable model with Jacobian loss in cloude_brainstorming.md.
- [x] Simple model (pixel_halo.py): lamp curve, one halo kernel, onset per pixel, lost fraction, gentle sharing with one scale. Finds a wall, about 25% lost (PG 1057: ~20%), adjacent rows, sharing scale 0.42 of noise. Free Chebyshev curve rejected by group 2/1 dimming. First dimming step right, last group not. Depths not yet better than the lamp sum.
- [x] Delta-driven sharing (pixel_delta.py): lamp curve below 20 kDN (within 0.6% of the earlier one), four directions, one length, onset per pixel. Free gate width 10.9 kDN, loss 461k (previous best 268k). Adjacent pixels only. No dimming steps without lost charge. Depths 302-395 ppm vs lamp sum 166. Not converged.
- [x] Wall model (pixel_wall.py): lowest loss (221k), cascade reproduced, dimming steps close (.872 .871 .738 vs .855 .853 .703). Depths 329-388 ppm vs lamp sum 166: columns too alike (model factor pattern 0.08% vs 0.80%).
- [x] Residuals of the wall fit: row 15 fitted (0.09%, no repeat); the onsets already carry the per-pixel pattern (r +0.64 with the measured factor). Repeating residuals are in neighbours and column sums. Per-pixel curve not justified within this model.
- [x] Held-out WASP-39 converged (loss/value 40 vs training 2-18): real mismatch. Sharing amplitude on difference: beta -0.12, loss 221k -> 207k, factor pattern r +0.49, depths 357 (no gain). Loss tracks fill speed (rank 0.87); WASP-39 is the only visit where row 14 also fills: outside training range.
- [x] Trained on WASP-39 out-of-transit ramps (half columns, swapped, and all): its fit improves (40 -> 28-32), steps match within ~0.01, but depths unchanged even in trained columns (108-125: 360-386 vs lamp 120). Ramp fits don't fix response; next: transit response in the loss.
- [x] Static residual map (wall_w39all): repeats between halves of visits (r 0.88), row offsets (13 +0.42, 14 -0.28, 16 +0.23, 17 +0.18, 18 -0.21 %), column pattern correlates with the measured factor (row 16 r -0.60). Not flat field. Missing: per-core-pixel sharing amount, and asymmetric reach to two rows.
- [x] Self-consistent sharing (8 repeats, settles to 13 DN): after 7500 iterations no improvement (loss 303k vs 287k, WASP-39 30.1 vs 27.6, depths 326 vs 341), beta still drifting. Residual still tracks the factor. Next: per-pixel sharing amount.
- [x] Warm-start bug fixed (WASP-39 light map dropped). Per-pixel sharing amount (spA): loss 230k, WASP-39 16.6, core residual 24 DN, rough depth scatter 146 ppm vs lamp sum 166 (both halves better). Amounts traded against global amplitude (row 15 ~3.7). Up/down reach adds nothing. Self-consistent (scC, fair start) still worse.
- [x] Half-visit test of per-pixel sharing factors: agree r 0.50-0.65 (partly real); WASP-39 truly held out: loss 26-32, rough depth scatter 210-252 ppm vs lamp sum 166 (no gain without WASP-39's own ramps).
- [x] All 12 other visits, WASP-39 fully held out (from wall_dp): per-pixel sharing improves WASP-39 (40.0 to 28.3, depths 357 to 262 ppm) but not to the lamp sum (166). Overshoots late dimming where row 14 fills.

## 2026-11-10: moving boundaries and the post-fill law (architect pass)

- [x] Early WASP-39 misfit is post-fill error leaking through the free light (absolute-error fit pins one group); light from groups 1-2 (`pre2`): 5-20 kDN miss 162 -> 31 DN.
- [x] Moving pixel boundaries in physical space (pixel_subpix.py): light-free test gets the 60/40 split (rows 14/16 +940/+479 against +889/+514 measured); pixel-space law gives about 650/650.
- [x] Wall is a fixed recorded level (clamped node); capacitance removal creates a false 100-150 DN decline. Fixed per-pixel bias offset 9-18 DN in two families of visits (superbias mismatch).
- [x] Per-pixel passed-on fraction (keep2 vs one2): next to full 696 -> 544 DN held out; fitted fractions r 0.97 with census but 0.09 low. More iterations don't fix held-out misfit. Census over 18 visits: fraction is a pixel property (r 0.89). TOI-4010 has two adjacent full pixels: the training set for the hop law. Next steps in cloude_brainstorming.md.

## 2026-11-11: noise model, offsets, forward model (pixel space)

- [x] pixel_subpix.py switches noise / off / fwd. Held-out WASP-39 per-group misses: 5-20 kDN 136 -> 38 DN, full pixels 251 -> 39 DN (forward model). Next to full unchanged (~500 DN). Core offsets absorb the group-1 deficit; needs a per-visit first-group term. Re-test moving boundaries under the new loss.
- [x] Equal-terms test: moving boundaries beat pixel space only at 20-40 kDN (54 vs 94 DN). Per-visit first group 0.985-1.017. Faint-only offsets expose a row-15 group-1/2 misfit of several hundred DN that free offsets hid. TOI-4010 in training: column loss at groups 4/5 down by 0.3-0.5 kDN.
- [x] Second exponential after a fill (pixel space): spill A2 0.78, L2 1.9 kDN trims group-5 column loss (-1021 -> -878); second kernel reproduces the old shape, no gain. Row 15 group 1-2 misfit untouched: needs a per-pixel response.
- [x] Term from the wall (spillw): passed-on fraction 0.42 at the fill rising to 0.72 over 3 kDN spilled; loss -9%, next to full 369 -> 296 DN, column loss groups 4/5 -598/-1021 -> -367/-431. Amplitude at its bound.
