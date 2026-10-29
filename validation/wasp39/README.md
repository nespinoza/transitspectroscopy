# WASP-39 b: NIRSpec PRISM vs NIRISS/SOSS with the self non-linearity correction

Test of whether the self non-linearity correction (`detector_calibration(self_linearity=True)`,
`docs/guides/self-linearity.md`) fixes the saturated range of the WASP-39 b PRISM transmission
spectrum, against NIRISS/SOSS. Data: ERS 1366, PRISM observation 4 (jw01366004001_04101_00001,
NRS1 SUB512, 21500 integrations x 5 groups) and SOSS observation 1 (jw01366001001_04101_00001,
537 integrations x 9 groups). Orbit fixed to Carter, May et al. 2024 (arXiv:2407.13893, Table
1): P = 4.0552842 d, a/R* = 11.390, i = 87.7369 deg, e = 0, T0 2459771.335647 (PRISM) and
2459787.5567843 (SOSS, BJD TDB). All numbers below are from these runs; the log of the study is
in `Claude_progress.md` (October 2026 entries).

## Results

![Spectrum](results/spectrum_prism_soss.png)

PRISM - SOSS on their common 0.04 um bins (SOSS order 2 for 0.60-0.84 um, order 1 for 0.88-2.84
um), against SOSS with the self correction; < 2.06 um is the PRISM saturated range (35 bins),
2.06-2.84 um is above it (20 bins):

| PRISM | < 2.06 um: mean (ppm) | rms (ppm) | chi2 | 2.06-2.84 um: mean (ppm) | chi2 |
|---|---|---|---|---|---|
| CRDS | +140 +- 12 | 779 | 2024 | +189 +- 33 | 36 |
| self | -254 +- 12 | 608 | 2141 | +117 +- 33 | 22 |
| CRDS, saturated core masked | +2522 +- 20 | 2224 | 13413 | +189 +- 33 | 36 |
| self, saturated core masked | -56 +- 19 | 410 | 379 | +117 +- 33 | 22 |
| CRDS, core +-1 row masked | +772 +- 24 | 785 | 1236 | +189 +- 33 | 36 |
| **self, core +-1 row masked** | **+18 +- 23** | **411** | **181** | +118 +- 33 | 22 |
| hybrid (shared correction on the core) | +804 +- 13 | 1946 | 9048 | +117 +- 33 | 22 |

1. **The self correction alone does not fix the saturated range.** Deep PRISM dips at 0.94,
   1.06 and 1.3 um (down to about -2000 ppm) remain with both CRDS and self. Above saturation
   the self correction improves the agreement (chi2 36 -> 22). The self correction makes the
   PRISM white-light depth 343 +- 3 ppm shallower than CRDS (20969 vs 21319 ppm; SOSS order 1:
   -56 +- 1 ppm, 21164 vs 21219 ppm).
2. **Masking the saturating pixels fixes it, but only with the self correction.** 270 pixels
   saturate in more than 0.1% of the integrations: the trace core, columns 63-140, up to 5 per
   column. The other 358 pixels that saturate at some point are cosmic-ray hits. Masking the core
   (and the rows next to it) in every integration removes the dips: PRISM - SOSS +18 +- 23 ppm,
   rms 411 ppm. Some excess scatter remains (chi2 of about 5 per bin). With CRDS, masking makes
   the spectrum much worse.
3. **Why: charge spilled from the saturated pixels.** In the raw mean ramps, the pixels next to
   the core and a faint halo up to ~7 rows from it (columns ~90-125, where the core saturates
   earliest) accelerate. One halo pixel at only 1.4 kDN has its last group increment 12% above
   its first, which no count-dependent non-linearity explains. CRDS keeps this acceleration
   (median (h4-h3)/(h1-h0) of the core neighbours 1.21); the per-pixel self fit removes it
   (1.001) and lowers those rates by 4-10%. Once the core is masked, these pixels carry the flux
   of the saturated columns, so the outcome depends on how well they are corrected.
4. **A correction shared by all pixels (counts alone) does not work.** It is needed for the 258
   early-saturating pixels, which have fewer than the 5 groups a per-pixel cubic needs. Fitted on
   2352 pixels: a2 = 0.0639, a3 = 0.0144, top 52748 DN, nearly independent of the minimum counts.
   It leaves 3.3% pixel-to-pixel rms in the linearity of bright 5-group pixels (per pixel: 0.12%,
   CRDS: 5.0%), as does a shared residual on top of CRDS. Applied to the core through the
   pipeline ('hybrid'), it is worse than CRDS (chi2 9048).

![Pixels](results/pixels_self_vs_crds.png)

Panels of `pixels_self_vs_crds.png`:

- (a) mean counts, with the masks outlined;
- (b) pipeline rates, self over CRDS (the core keeps CRDS in both);
- (c) local gain dh/dx of three example pixels;
- (d) their mean-ramp group increments, raw, CRDS and self;
- (e) the linearity of the corrected mean ramps of every 5-group pixel.

## PRISM precision: per-bin extraction and fixed limb darkening

![Precise spectrum](results/spectrum_prism_soss_precise.png)

The PRISM spectrum above (box extraction of radius 10, q1 and q2 free in every bin) had depth
errors of 170, 64, 115 and 275 ppm (medians in 0.6-2.06, 2.06-3, 3-4 and 4-5.34 um). Two causes:

- **The light curves scattered well above photon noise in the red.** The scatter reached about
  2.4 times photon noise at 4.6 um, and 1.5 times the pipeline's own errors. The 21 aperture rows
  add read noise and residual 1/f noise where the trace is a few rows wide. The noise is white in
  time and uncorrelated between bins, so a common-mode correction does not help.
- **Free limb darkening in every bin** inflates the depth errors by about 25%.

The fixes:

1. **Extraction chosen per bin** (`wasp39_prism_extractions.sh`, `wasp39_select.py`). There are
   five candidates: package box extractions of radius 10, 6, 4 and 3, and a fixed-profile optimal
   extraction (`wasp39_optimal.py`: Horne weights P/V, from the median frame and each pixel's
   measured scatter, the same in all integrations). For every 0.04 um bin, the candidate with the
   lowest point-to-point light-curve scatter on segment 1 is used in all segments. The choice uses
   the noise only, not the depths (`results/prism_extraction_choice.json`).
   - **Choices:** the optimal extraction in 29 of the 37 saturated-range bins (where the masked
     core leaves the flux in the wings), and the radius-3 box in 78 of the 81 bins above 2.06 um.
   - **Noise relative to the radius-10 box:** 0.90, 0.92, 0.80 and 0.62 in the four ranges.
   - **The package's own optimal extraction** fails on the masked frames ('profile rejection
     removed an entire column').
2. **Fixed limb darkening:** q1 and q2 come from a free fit to 0.2 um bins, interpolated linearly
   in wavelength and fixed in the 0.04 um bins (`wasp39_spectrum.py --ld`). SOSS is fitted the
   same way, from its own 0.2 um bins.

| PRISM depth error (median, ppm) | 0.6-2.06 | 2.06-3 | 3-4 | 4-5.34 um |
|---|---|---|---|---|
| box r10, free LD (before) | 170 | 64 | 115 | 275 |
| per-bin extraction, free LD | 159 | 59 | 91 | 169 |
| box r10, fixed LD | 139 | 52 | 94 | 235 |
| **per-bin extraction, fixed LD** | **128** | **48** | **74** | **138** |

- **Light-curve scatter:** now 1.18, 1.21 and 1.40 times photon noise (median; gain 1.41 e/DN
  from CRDS) at 2.06-3, 3-4 and 4-5.34 um. In the saturated range, the masked core takes most of
  the photons, so the errors there stay larger.
- **White-light depth:** 21342 +- 17 ppm.
- **PRISM - SOSS (both with fixed LD):** < 2.06 um +12 +- 18 ppm, rms 342 ppm (was 411), chi2
  232 for 34 dof; 2.06-2.84 um +144 +- 26 ppm, chi2 30 for 19 dof. The scatter between the two
  modes went down, but chi2 went up, because the errors shrank more than the disagreement.
  Residual differences of a few hundred ppm remain in the saturated range.

## PRISM saturated range: keep the core, cut groups instead of masking pixels

The CRDS saturation flag is not the full well. In segment 1, the counts flatten at about 55.5
kDN above bias in every pixel, while the CRDS thresholds of those pixels are 46-54 kDN. Only
the trace peak (row 15, columns 68-134) actually fills, at group 2 or 3. Of the 270 masked
core pixels, 165 never cross the CRDS threshold in the mean ramp.

![Self non-linearity up to the actual full well](results/fullwell_ramps.png)

**Degree of the self correction** (`wasp39_fullwell_ramps.py`, `wasp39_fullwell_fit.py`,
`wasp39_fullwell_figure.py`; held-out columns):
- A pixel has 5 groups, so a per-pixel polynomial is at most cubic. That is enough next to the
  peak (chi2/dof 7.4 and 3.0 in rows 14 and 16), not on it (28 in row 15).
- Row 15 needs degree 4: a row-shared a4 on top of the per-pixel cubic gives 7.6; per-pixel a2
  plus row-shared a3 and a4 gives 13.9 (residuals 0.07% of the rate). Degrees above 4 do not
  help.
- A curve shared by all pixels fails at any degree (chi2/dof 165-1400): as a pixel fills, charge
  moves to its neighbours (the peak flattens, rows 14 and 16 steepen, even at 15 kDN), so the
  ramp shape depends on the pixel's place in the trace profile.

**Charge spill.** Once a pixel is full, its charge spills to pixels up to about 5 rows and 10
columns away, including along row 15; pixel (16,100) speeds up by 90-450% after its neighbour
fills. No function of a pixel's own counts describes this, so the groups read after any pixel
within 6 rows and 10 columns is full cannot be used. With that cut, no clean group is left
above any CRDS threshold: the extra range between the CRDS threshold and the full well is
always read after a spill.

**Group cut** (`wasp39_truncation.py`, `wasp39_stage1.py <...> <groups.npy>`). Every pixel keeps
the groups read before any pixel within 6 rows and 10 columns of it is full (1168 pixels,
columns 58-144; 637 keep 2 groups, 391 keep 3, 140 keep 4), the same in all integrations. The
CRDS saturation step is skipped.

- **Precision:** median depth errors below 2.06 um drop from 128 to 47 ppm. The masked
  extraction kept only 4-6% of the flux there.
- **Linearity of the cut pixels:** with the degree-4 self correction (`wasp39_quartic.py`), the
  2-group columns (0.9-1.67 um) come out 150-920 ppm too deep (PRISM - SOSS +319 +- 10 ppm below
  2.06 um). Depths per pixel from the raw groups show why: the rows next to the peak are 2-3k
  ppm too deep, because the charge they receive from the peak depends on the peak's brightness,
  which a correction in their own counts cannot follow with 2 groups. The column sum conserves
  the charge that moves, if every pixel gets only a classical (per-pixel) correction: the cut
  pixels take the CRDS correction, the others keep the self correction.
- **Every pixel counts:** dropping a pixel next to the peak breaks that conservation. In the cut
  region, pixels flagged TELEGRAPH, OTHER_BAD_PIXEL or UNRELIABLE_BIAS/SLOPE (but not DO_NOT_USE)
  are kept (`WASP39_KEEP_BAD`); (16,106) and (14,129) had made their bins 600-1300 ppm too
  shallow.

| PRISM - SOSS, < 2.06 um (fixed LD) | PRISM error | mean | rms | chi2 / 36 |
|---|---|---|---|---|
| core +-1 row masked (before) | 128 | +15 +- 17 | 337 | 233 |
| group cut, degree-4 self | 48 | +319 +- 10 | 263 | 1584 |
| group cut, CRDS in the cut region | 47 | +32 +- 10 | 235 | 528 |
| **... and flagged pixels kept** | **47** | **+63 +- 10** | **170** | **333** |

In 0.08 um bins, PRISM - SOSS has an rms of 117 ppm (272 masked) for a median error of 45 ppm
(92): adjacent 0.04 um bins partly anti-correlate (e.g. 1.18 and 1.21 um, +411 and -386 ppm),
as charge also moves between columns. Above 2.06 um, where nothing changed, the two modes differ
with chi2 56 for 19 bins.

![PRISM with the group cut vs SOSS](results/spectrum_prism_soss_groupcut.png)

## Pipeline choices and caveats

- **Stage 1:** package flow (`ts.jwst.load`, `detector_calibration` with TSO jump, `fit_ramps`
  with the group 1/f correction before linearity). It runs in chunks of 1/3 of a segment
  (memory, 8 GB). Each chunk's group 1/f template is aligned to the first chunk's (the column
  median over background pixels of the difference is removed), so the template's 1/f imprint is
  the same throughout.
- **One-group ramps are kept** (`parameters['ramp_fit']['suppress_one_group'] = False`).
  Pixels that saturate after group 0 in some integrations would otherwise lose their flux in
  those integrations: the white light jumped by +-1.2% between integrations.
- **Stage 2:** the SATURATED bit is cleared before `stage2(mask_dq=True)`. A rate fitted from
  the unsaturated groups is valid, but keeps the flag.
- **PRISM:** box extraction, with the traces of the first CRDS segment reused for every segment
  and variant. `AssignWcsStep` fails on PRISM with jwst 3.0.0, stdatamodels 6.0.0 and astropy
  7.2.2 (`Rotation3DToGWA.evaluate`); it is patched in `wasp39_stage2.py` only. Wavelengths agree
  with the STScI x1dints to 2e-4 um (median).
- **SOSS:** the package's joint (deblended) optimal extraction. Box extraction loses order 1
  above 2.13 um, where the orders overlap.
- **Self correction:** one fit per exposure, from the mean ramps of all chunks (2196 PRISM
  pixels, 117611 SOSS pixels). Pixels with fewer than 5 unsaturated groups keep CRDS.
- **Light curves:** fitted by least squares, with the orbit fixed and a linear baseline. The
  quadratic limb darkening (q1, q2) is free in every bin, because ExoTiC-LD, which the paper
  used, is not installed here. Errors are scaled by the residual scatter and a time-averaging
  beta factor. Depth differences between two variants of the same mode are paired, from
  light-curve ratios. The first 1000 PRISM integrations (a settling ramp) are left out.
- **Comparison with the paper:** this reproduces the analysis, not the published spectra point
  by point; their tabulated values were not compared.

## Files

| File | Purpose |
|---|---|
| `wasp39_stage1.py` | Stage 1 of a chunk: `crds`, `fit` (self fit), or a named variant with a coefficients file |
| `wasp39_combine_fit.py` | One self fit per exposure from the chunk mean ramps |
| `wasp39_stage2.py` | PRISM stage 2 of a segment (optional static mask) |
| `wasp39_soss_stage2.py` | SOSS extraction (box or joint optimal) |
| `wasp39_spectrum.py` | White and binned light-curve fits; paired differences |
| `wasp39_compare.py` | PRISM - SOSS statistics and figure for any PRISM variants |
| `wasp39_saturation_mask.py` | Static mask of the pixels that saturate in > 0.1% of the integrations |
| `wasp39_global_fit.py` | Counts-only correction shared by all pixels, and the hybrid map |
| `wasp39_prism_extractions.sh`, `wasp39_optimal.py`, `wasp39_select.py` | Candidate PRISM extractions and the per-bin choice |
| `wasp39_final_figure.py`, `wasp39_pixels_figure.py` | The spectrum and pixel figures |
| `wasp39_prism.sh`, `wasp39_prism_masked.sh`, `wasp39_soss.sh`, `watchdog.sh` | Drivers (sequential) and a memory/disk watchdog |
| `results/*_spectrum_*.npz` | Spectra of every variant (depth, error, limb darkening, residuals, paired differences) |
| `results/prism_vs_soss.*`, `results/prism_followups*.*` | Comparisons (figures and JSON) |
| `results/prism_self_linearity.npz`, `results/prism_global_linearity.npz` | PRISM self fit (with mean ramps) and the shared correction |
| `results/saturation_mask_*.npy` | The two masks |
| `wasp39_fullwell_ramps.py`, `wasp39_fullwell_fit.py`, `wasp39_fullwell_figure.py` | Mean ramps up to the actual full well; fits by degree; figure |
| `wasp39_truncation.py`, `wasp39_quartic.py` | Groups kept per pixel and their degree-4 self correction |
| `results/fullwell_*`, `results/prism_trunc*` | Full-well fits, groups kept, coefficients, extraction choice |

## Reproduce

Run from the repository root (`PYTHON` selects the interpreter; raw data in
`validation/data/wasp39_{prism,soss}/`; outputs in `validation/runs/wasp39/`, about 25 GB of rates):

```sh
bash validation/wasp39/wasp39_prism.sh                 # self fit, CRDS and self stage 1 + 2
bash validation/wasp39/wasp39_soss.sh
bash validation/wasp39/wasp39_prism_masked.sh crds self
python validation/wasp39/wasp39_global_fit.py validation/runs/wasp39/prism/self_linearity.npz \
    validation/runs/wasp39/prism/global_linearity.npz validation/runs/wasp39/prism/hybrid_linearity.npz
bash validation/wasp39/wasp39_prism.sh hybrid validation/runs/wasp39/prism/hybrid_linearity.npz
bash validation/wasp39/wasp39_prism_extractions.sh self grow1
python validation/wasp39/wasp39_select.py validation/runs/wasp39/prism spec_self_grow1 \
    ,r6,r4,r3,opt validation/runs/wasp39/prism/spec_self_grow1_best choice.json
python validation/wasp39/wasp39_compare.py validation/runs/wasp39 out.png out.json \
    crds self self_core self_grow1 hybrid
```

Group cut (after the self fit above; segment 1 mean ramps; `R=validation/runs/wasp39/prism`,
`D=validation/data/wasp39_prism`, `C=~/crds_cache/references/jwst/nirspec`):

```sh
python validation/wasp39/wasp39_fullwell_ramps.py $D/jw01366004001_04101_00001-seg001_nrs1_uncal.fits \
    $C/jwst_nirspec_superbias_0299.fits $C/jwst_nirspec_saturation_0028.fits $R/fullwell_ramps_seg001.npz
python validation/wasp39/wasp39_truncation.py $R/fullwell_ramps_seg001.npz $R/self_linearity.npz \
    $R/trunc_linearity.npz $R/trunc_groups.npy
# trunccrds_linearity.npz: self_linearity.npz with the pixels of trunc_groups.npy < 5 set to NaN
export WASP39_KEEP_BAD=$R/trunc_groups.npy
bash validation/wasp39/wasp39_prism.sh trunccrds $R/trunccrds_linearity.npz $R/trunc_groups.npy
# spec_trunccrds_none_seg*.npz: links to spec_trunccrds_seg*.npz; saturation_mask_none.npy: all False
bash validation/wasp39/wasp39_prism_extractions.sh trunccrds none
python validation/wasp39/wasp39_select.py $R spec_trunccrds_none ,r6,r4,r3,opt $R/spec_trunccrds_best choice.json
python validation/wasp39/wasp39_spectrum.py prism $R/spectrum_trunccrds_best_ld.npz \
    $R/spec_trunccrds_best_seg00{1,2,3,4}.npz --edges 0.60,0.64,...,5.32 --skip 1000 \
    --ld $R/spectrum_best_wide.npz
```

`wasp39_soss.sh` runs the SOSS self fit, stage 1 and box extraction. The spectra used here come
from the joint optimal extraction, `wasp39_soss_stage2.py validation/runs/wasp39/soss <variant>
<prefix> optimal`, which writes `<prefix>_order1.npz` and `_order2.npz`. The PRISM spectra are
fitted with `wasp39_spectrum.py prism <out> <spec_seg00{1,2,3,4}.npz> --edges
0.60,0.64,...,5.32 --skip 1000`, and the SOSS spectra with `wasp39_spectrum.py soss`, 0.04 um
bins (order 1: 0.88-2.84 um; order 2: 0.60-0.84 um). Fixed limb darkening: first fit 0.2 um bins
(PRISM 0.60-5.40 um; SOSS order 1 0.88-2.84 um in 0.2 um bins to 2.68, then 2.84; order 2
0.60, 0.72, 0.84), then pass that output to `--ld` in the 0.04 um fits.
