# How the NRS1 calibration-limit reference file is defined

*transitspectroscopy, 2026-12-20. File: `runs/prism_multi/ref/prism_nrs1_calibration_limit.fits`, built by `prism_multi/make_calibration_limit_ref.py`. It has the layout of the CRDS saturation reference and is given to the JWST saturation step in its place.*

## Summary

- **What the file holds.** For every pixel, the raw signal (DN, bias included) above which its reads are not used. It is a *calibration limit*: the level up to which we can calibrate the pixel's response, not the level where the pixel physically saturates.
- **The rule.** limit = clamp − 2 kDN. The clamp is the level at which a pixel's recorded signal stops rising.
- **Where the clamp comes from.** For the 230 pixels a star has filled, it is measured on the sky. For every other pixel it is predicted as the CRDS saturation value divided by 0.9623.
- **Where the factor comes from.** At the 230 measured pixels, the CRDS value is 0.9623 times the clamp for the pixels that follow the relation most tightly (132 of them, scatter 117 DN). The factor is the slope of a line through the origin fitted to those pixels.
- **Main caveat.** The factor is measured inside a band of the detector where the CRDS values are 2.3 kDN lower than around it. It is tested only inside that band, which holds the PRISM SUB512 spectrum.

## 1. What the clamp is

A pixel under a bright star accumulates signal read after read until it can hold no more. From then on its recorded level stays at one value while the star keeps shining. That value is the pixel's **clamp**.

![Figure 1. Raw median ramps of four pixels that fill during the WASP-39 exposure, and of one that does not. Each filled pixel stops at its own level (bars on the right): its clamp. The clamps of these four differ by 3.3 kDN.](prism_multi/doc/calibration_limit/fig_clamp.png)

How it is measured (`saturation_cut.py` part A, `core.calibration_limit.exposure_clamps`):

- The median ramp of each archive exposure is taken in raw DN, bias included, because that is what the saturation step compares with the reference file.
- A pixel counts as filled when a group difference falls below half of its first one, at a level above 25 kDN.
- The clamp of a filled pixel is the highest raw level of its median ramp. Where several visits fill the same pixel, the median over visits is used.

What was found:

- 230 pixels have a measured clamp, in subarray rows 13 to 17 and detector columns 1090 to 1159, from 18 visits.
- The median clamp is 62.32 kDN, and 16 to 84 % of the pixels lie between 61.69 and 62.96 kDN.
- 113 pixels were filled in more than one visit. Their clamp repeats between visits with a scatter of 19 DN (5 to 95 %: −49 to +57 DN). The 0.66 kDN spread between pixels is therefore a property of the pixels, not measurement error.
- In 137 of the 230 pixels the ramp was still creeping up by more than 300 DN in its last group. Section 3 shows this does not change the factor.

## 2. The CRDS saturation values at the measured pixels

The pipeline's own file for this detector is `jwst_nirspec_saturation_0028.fits`. Figure 2 shows its values at the 230 pixels.

![Figure 2. Left: CRDS saturation values (blue) and measured clamps (black outline) at the 230 pixels. Right: their ratio pixel by pixel, with the adopted factor in red.](prism_multi/doc/calibration_limit/fig_crds_hist.png)

| Quantity at the 230 pixels | Median | 16 to 84 % | Full range |
|---|---|---|---|
| Measured clamp (kDN) | 62.32 | 61.69 to 62.96 | 60.76 to 64.51 |
| CRDS saturation (kDN) | 59.87 | 58.60 to 60.74 | 47.80 to 63.05 |
| CRDS minus clamp (kDN) | −2.35 | −3.75 to −1.68 | −14.1 to −0.6 |

- The CRDS value is never above the clamp.
- The ratio CRDS / clamp has a narrow peak at 0.962 and a tail of lower values.

### How the CRDS file was made

From its header, its CRDS page and the ESA technical note that describes the method (S. Birkmann 2016, ESA-JWST-SCI-NRS-TN-2016-004):

- It comes from ground data of the flight detectors (FPA106, Goddard Detector Characterization Lab, 38.5 K, window readout). The header lists one exposure and says the data were "taken with different conversion gain and scaled to correct one using OTIS data" (`GAINFACT` 1.429).
- For each pixel a fourth-order polynomial is fitted to a flat-field ramp. Reads are dropped from the end until the fit is acceptable. The level of the last read kept, plus the ground bias, is the saturation value.
- The note defines the value as "the number of counts up to which the non-linearity is considered to be correctable".
- The file was redelivered in October 2022 with a corrected flag table. Its values are the 2017 ground ones.

So the CRDS value is not a measured clamp. It is the last read a polynomial could fit, which sits a little below the clamp. That explains why it is never above the clamp, and why a fixed relation to the clamp is plausible for most pixels. The note does not state a fraction; the factor below is our measurement.

## 3. How the factor was obtained

The model is one number: CRDS = f × clamp. It is fitted by least squares as a line through the origin, using only the pixels that follow it most tightly (`core.calibration_limit.clamp_factor`):

- **Step 1.** Start from the median of CRDS / clamp.
- **Step 2.** Compute each pixel's residual, CRDS − f × clamp, and the robust scatter of the kept pixels (1.4826 times the median absolute deviation).
- **Step 3.** Drop the pixels further than 3 times that scatter from the line, and refit f on the rest.
- **Step 4.** Repeat until the kept set no longer changes.

![Figure 3. Left: CRDS value against measured clamp for the 230 pixels, with the pixels kept in the fit in blue and the fitted line in red. Right: residuals from the line.](prism_multi/doc/calibration_limit/fig_regression.png)

Result: **f = 0.96226 ± 0.00016**, from 132 of the 230 pixels. The kept pixels lie within −307 to +279 DN of the line, with a scatter of 117 DN.

| Check | Factor |
|---|---|
| Adopted (clip at 3 times the scatter, 132 pixels) | 0.96226 |
| Clip at 2 / 2.5 / 4 / 5 times the scatter (112 to 139 pixels) | 0.96235 / 0.96233 / 0.96221 / 0.96221 |
| Median of CRDS / clamp over all 230 pixels | 0.96211 |
| Only the 93 pixels whose ramp is flat in its last group | 0.96208 |

The factor moves by less than 0.0003 under these choices, which is 20 DN at 62 kDN.

Pixels not on the line:

- 59 % of the 230 pixels are within 500 DN of the line and 73 % within 1 kDN.
- 20 % are more than 1 kDN **below** it (down to −11.8 kDN). For these, CRDS / f under-predicts the clamp, so a limit built from it is lower than needed: reads are discarded early, which costs signal but not accuracy.
- 8 % are more than 1 kDN **above** it (up to +1.7 kDN). For these, CRDS / f over-predicts the clamp. See the check in section 4.
- Neither group is marked in the CRDS flags, and neither is related to whether the ramp was flat at its end.

## 4. The rule that builds the file

| Pixel | Clamp used | Limit written |
|---|---|---|
| Measured on the sky (230) | the measured clamp | clamp − 2 kDN |
| Every other pixel with a CRDS saturation check | CRDS / 0.96226, at most 65,535 | clamp − 2 kDN |
| CRDS flag NO_SAT_CHECK (10,998 in the file, 34 in SUB512) | none | 65,535 and the CRDS flag, unchanged |

- **Margin of 2 kDN.** From the transit tests (`saturation_cut.py` part E): flagging reads 2 to 12 kDN below the clamp changes transit depths by less than 20 ppm, while within 1 kDN of it they move by 60 to 400 ppm.
- **Cap at 65,535.** The recorded signal cannot pass the range of the converter, so no clamp can be higher. This sets the highest limit to 63,535 DN and applies to 445 pixels of SUB512.
- **Measured values win.** Where a clamp was measured it is used as it is, not the prediction.
- **Layout.** Same rows, columns, extensions and flags as the CRDS file, so the pipeline selects and cuts it the same way. The measured clamps are stored in an added `MEASURED_CLAMP` extension, and the factor and margin in the header (`CLAMPFAC`, `CLAMPMRG`).
- **Use.** With `n_pix_grow_sat = 0`: only the pixel at its limit is flagged, not its neighbours.

![Figure 4. The CRDS file and the new file: whole file, SUB512 window, their difference in SUB512, and histograms of the SUB512 values. The spike at 63.5 kDN is the cap.](prism_multi/doc/calibration_limit/fig_new_vs_crds.png)

In the SUB512 window the new limit is CRDS + 0.34 kDN for the typical pixel (5 to 95 %: +0.13 to +0.42 kDN) and is higher than CRDS in 97 % of pixels. The pixel-to-pixel pattern of CRDS is kept. At the measured pixels the two differ by more, from −0.9 to +4.4 kDN (5 to 95 %), because there the measured clamp replaces the prediction.

### Check: predicting the pixels we measured

If the 230 measured pixels had not been measured, the rule would have given them CRDS / f − 2 kDN. Compared with their true clamps:

- the predicted limit is 2.0 kDN below the clamp for the median pixel (5 to 95 %: 6.1 to 0.7 kDN below);
- it is never above the clamp;
- for 8.3 % of the pixels it is within 1 kDN of the clamp, the zone where the transit tests showed depth changes of 60 to 400 ppm.

The previous version of this file used one constant (58.99 kDN) for unmeasured pixels, which left none of the measured pixels within 1 kDN of its clamp, at the price of ignoring all pixel-to-pixel structure. The CRDS file itself leaves 3.9 % within 1 kDN.

### Check: a transit test with each visit held out

The check above uses levels. This one uses transit depths (`prism_multi/calibration_limit_transit_test.py`). For five TRAPPIST-1 visits and WASP-39 b, the clamps come from the other visits only, the factor is refitted on those, and the pixels that only the held-out visit fills get the predicted clamp. The depth of every bright 3-column box is compared with its depth for limits 12 kDN below the clamp, where no read near a fill is kept. The response is the shared curve plus the model redistribution, as in the tests that set the 2 kDN margin.

- **TRAPPIST-1: no change.** Every pixel these visits fill has a clamp from another target. No bright box changes its flags between this rule and the previous constant (58.99 kDN). The depth difference is −19 ± 7 ppm for both.
- **WASP-39 b: one box changes.** 26 pixels are filled by this visit only. Their predicted limit is 2.06 kDN below their own clamp for the median pixel and 0.75 kDN below it at the closest; two are within 1 kDN. Five pixels change the reads they keep. With whole-box flags one box changes its depth, by −36 ppm against an error of about 35 ppm. The mean over the 14 boxes with flags is −32 ± 10 ppm, against −28 ± 10 ppm with the constant and −32 ± 10 ppm with the CRDS values as they are.
- **One pixel shows the cost of the low tail.** At SUB512 row 15, column 133 the CRDS value is 52.8 kDN and the clamp is 61.5 kDN. The predicted limit is 6.7 kDN lower than the clamp requires and drops one read (at 56.8 kDN) that the measured clamp keeps. The depth of its box differs by 219 ± 27 ppm between the two. In the file as written this pixel has its measured clamp.
- **Two pixels show the gain.** At SUB512 row 15, columns 63 and 139, the last read is at 59.2 kDN and the pixel never fills. The constant (58.99 kDN) dropped that read; the predicted limits (60.6 and 59.8 kDN) keep it.

The test separates the rules only at the few pixels whose reads fall between two limits: these ramps have five groups, about 10 kDN apart at the brightest pixels.

## 5. Caveats and tests still to run

![Figure 5. CRDS saturation minus the file's own bias extension. A band with the footprint of a slit spectrum is 2.3 kDN lower than the rows around it. All measured clamps (red) lie inside it.](prism_multi/doc/calibration_limit/fig_crds_band.png)

- **The factor is measured inside a low band of the CRDS file.** In detector rows about 953 to 986 and columns above about 740, the CRDS values are 2.3 kDN lower than in the rows around them. The band has the footprint of a slit spectrum. Neither the header nor the technical note explains it, and the linearity file made in the same run shows no such band. All 230 measured clamps are inside it.
- **Outside the band the factor is untested.** If the band is a real property of those pixels, the factor holds everywhere. If instead the CRDS values are too low only in the band, then outside it CRDS is already close to the clamp, and CRDS / f − 2 kDN would sit about 0.4 kDN above the clamp. The PRISM SUB512 spectrum lies inside the band except for the top four rows of the window. Columns below about 740 of SUB2048 and most of SUB1024A lie outside.
- **Test that settles it.** Clamps measured on the sky outside the band, from the G395H archive ramps (SUB2048) now being fetched. Until then this file should be used for PRISM SUB512 only.
- **The 8 % of pixels above the line.** An extra margin for predicted pixels would protect them. It is not applied.
- **One detector, one mode.** The factor comes from NRS1 pixels under the PRISM spectrum. NRS2 has its own CRDS file and needs its own measurement.
- **A factor or an offset.** Over the range of clamps we have (60.8 to 64.5 kDN), CRDS = 0.9623 × clamp and CRDS = clamp − 2.35 kDN cannot be told apart. The factor was chosen.

## Reproduce

Run from `validation/` with `PYTHONPATH=prism_multi`:

- `python prism_multi/saturation_cut.py` (part A measures the clamps)
- `python prism_multi/make_calibration_limit_ref.py` (fits the factor and writes the file)
- `python prism_multi/calibration_limit_transit_test.py` (the held-out transit test)
- `python prism_multi/doc/calibration_limit/figures.py` (the figures of this note)
- `python prism_multi/md_to_pdf.py prism_multi/doc/calibration_limit/calibration_limit.md prism_multi/doc/calibration_limit/calibration_limit.pdf`

Sources: CRDS page of `jwst_nirspec_saturation_0028.fits` (jwst-crds.stsci.edu); S. Birkmann 2016, *NIRSpec Saturation and Non-Linearity Correction Reference Files for Build 7*, ESA-JWST-SCI-NRS-TN-2016-004.
