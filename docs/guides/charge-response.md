# Charge-response correction

The charge-response correction replaces the `linearity` step of `calwebb_detector1` for bright
time series. It takes each read back to charge with the pixel's own curve and removes the charge
the model says moved between pixels. It comes with a calibration-limit file that replaces the
saturation reference file.

It is trained for one mode so far: NIRSpec PRISM, NRS1, SUB512.

## Running it

```python
dataset.detector_calibration(
    charge_response='prism_nrs1_sub512_charge_response.fits',
    calibration_limit='prism_nrs1_calibration_limit.fits',
)
```

- `charge_response` is the reference file of `transitspectroscopy.core.charge_response.ChargeResponse`.
- `calibration_limit` is given to the JWST saturation step as `override_saturation`, with
  `n_pix_grow_sat = 0`: only the pixel at its limit is flagged, not its neighbours.
- Products carry `chresp` in their suffix. It cannot be combined with `self_linearity`.

## As a pipeline step

`transitspectroscopy.charge_decoupling.ChargeDecouplingStep` does the same correction as a step of the JWST pipeline
(alias `charge_decoupling`), in the place of `linearity`:

```python
from transitspectroscopy.charge_decoupling import ChargeDecouplingStep

result = ChargeDecouplingStep.call(ramp, response_file='prism_nrs1_sub512_charge_response.fits')
```

- The ramp must come from the `saturation` step run with the calibration-limit file, then `superbias` and `refpix`.
- CRDS has no reference type for the coefficients yet, so the file is given by name. Without it the step is skipped.
- Its options are those below, except `per_segment`: the step sees one segment per call. For an exposure in several
  segments, run it twice, as in "Exposures that do not fit in memory" (`save_state`, `stop_after_state`, then
  `user_state`). It warns when a segment comes without the exposure's state.
- `save_coverage=True` saves the maps described in "Pixels beyond the training".

## Options

Options go in `parameters['charge_response']`:

| Option | Default | Meaning |
| --- | --- | --- |
| `refit_profile` | `False` | Refit the trace profile in every integration instead of once |
| `spill_rows`, `spill_cols` | 2, 1 | Neighbours of a flagged pixel that get `DO_NOT_USE` |
| `exposure_flags` | `True` | One set of `SATURATED` flags for all integrations |
| `per_segment` | `False` | Fix the state from each segment instead of the whole exposure |

## Whole exposure or per segment

The step fixes three things once: which group differences are valid, the trace profile, and
which reads are flagged. By default they come from the median ramp of **all segments** of the
exposure, so a pixel near a threshold cannot switch treatment part-way through a time series.

With `per_segment=True` they come from each segment's own median ramp. This is what a step in
the JWST pipeline sees, because the pipeline gives a step one segment file per call.
Do not use it for a transit split over several segments: on WASP-39 b PRISM it changed six of 118
bins, all below 2 µm, by 100 to 1000 ppm.

## Flags

The step follows the JWST saturation step: it sets and clears the `SATURATED` bit only, and
leaves every other flag of a read. A pixel past its limit in the first read has that read
flagged too.

## Pixels beyond the training

Each pixel has its own term on top of the shared curve, known only up to the highest level that pixel reached in the
training visits. Above that level the term is held at its last value; a pixel without a term uses the shared curve
alone. **No pixel is flagged for this.** `transitspectroscopy.jwst_references.exposure_coverage` says which pixels
they are (0 trained, 1 above the trained level, 2 no term of its own), and the step logs the counts.

On WASP-39 b, 30 to 50 % of the light below 2 µm falls in pixels above their trained level.

- **An average set of parameters does not help.** Averaged over pixels, the terms are zero up to 30 kDN and
  0.25 ± 0.12 % at 50 kDN: the shared curve already is the average.
- **Effect on the depths:** drawing the unknown part from the well-trained pixels moves the depth of 0.3 to 0.7 µm wide
  bands by 15 to 30 ppm below 2.7 µm and 2 to 8 ppm beyond, and that of a single column by 70 to 140 ppm.
- **Letting the term grow in proportion to the level** straightens the ramps of 37 of the 49 pixels tested, but moves the
  band depths by up to 55 ppm with nothing to show which is right. The default stays as it is.

Numbers: `validation/prism_multi/untrained_pixels.py` and `untrained_pixels_w39.py`.

## Pixels whose level is not their charge

A curve can only be read at a level that says how much charge the pixel holds. In the TRAPPIST-1 h visit below, one
pixel on the trace (window row 14, column 125) starts every integration about 19 kDN above its neighbours. That extra
signal does not dim in transit, so its column came out about 700 ppm too shallow. CRDS does not flag the pixel, and in
WASP-39 b it behaves normally.

The step looks for such pixels in the exposure's median ramp: over the trace, the first read is a fixed share of the
first group difference, and a lit pixel (more than 300 DN per group) further from that share than 35 % of its first
group difference + 100 DN is one. It gets `DO_NOT_USE`, its level stays out of the charge moved between its neighbours,
and a warning names it. The rule finds only this pixel in TRAPPIST-1 h and none in WASP-39 b.

This is not the case of the pixels beyond the training above, which are corrected and not flagged.

## One group, averaged groups and the zero frame

- **One group per integration:** the read is taken back to charge with its pixel's curve. The charge moved between
  pixels is found from group differences, so it is not removed, and a warning says so. On the first reads of WASP-39 b
  the curve changes band depths by 250 to 920 ppm below 2.7 µm. Removing the charge moved before the first read too would
  change them by 10 ppm or less, because it stays within the column
  (`validation/prism_multi/one_group_depths.py`).
- **ZEROFRAME:** taken back to charge in the same way. Its zeros (bad or saturated pixels) stay zero.
- **Groups that average several frames:** corrected as they are, with a warning. The model was trained on one frame per
  group.

## Hot pixels

A hot pixel leaks about 0.5 % of its charge into each neighbour. The CRDS dark already contains that leakage, so the step
does not correct it: next to the hottest pixel in the WASP-39 b aperture the expected leak is 15.9 DN per group and the dark
holds 16.1 (`validation/prism_multi/hot_pixel_leakage.py`).

## Input levels

The step takes the levels the JWST `refpix` step produces. For SUB512 that step removes one
pedestal per group and leaves each column's 1/f offset, so a 1/f step must follow. On WASP-39 b
the white-light transit depth then agrees with the training levels to +3.3 ± 4.2 ppm
(`validation/prism_multi/refpix_levels_check.py`).

## The calibration-limit reference file

The file given as `calibration_limit` has the layout of the CRDS saturation reference. Its values are not physical
saturation: each is the raw signal above which a pixel's reads are not used.

- **Rule:** limit = clamp − 2 kDN, where the clamp is the level at which the pixel's recorded signal stops rising.
- **Measured pixels:** the clamp is measured on the sky (230 pixels for NRS1 PRISM SUB512).
- **Other pixels:** the clamp is the CRDS saturation value divided by 0.9623, capped at the ADC range. The factor is
  the slope of a line through the origin fitted to the measured pixels that follow it most tightly
  (`transitspectroscopy.core.calibration_limit.clamp_factor`).
- **Scope:** tested for PRISM SUB512 only. The factor is measured inside a band of the detector where the CRDS values
  are 2.3 kDN lower than around it; outside that band it is untested.

- **Transit test:** with each visit held out (clamps from the other visits, predicted clamps for the pixels only
  it fills), depths of bright columns do not change for TRAPPIST-1 and change in one 3-column box of WASP-39 b
  (−36 ppm, error 35 ppm) against the previous constant limit
  (`validation/prism_multi/calibration_limit_transit_test.py`).

The full definition, with figures, is in `validation/prism_multi/doc/calibration_limit/calibration_limit.pdf`.

## Exposures that do not fit in memory

The state must come from the whole exposure. When the segments cannot be held together, run the calibration twice.
The first pass, on each part, saves a summary of the ramps as they reach the step
(`parameters['charge_response'] = {'save_state': path, 'stop_after_state': True}`).
`transitspectroscopy.jwst_references.combine_exposure_summaries` joins the summaries. The second pass reads the joined
summary (`{'user_state': path}`).

Fixing the state from each segment alone changes the result. On WASP-39 b PRISM (four segments) two to four pixels
change their flag in the two middle segments. The white-light flux of those segments steps by 36 to 38 ppm at the
segment boundaries, the white-light depth changes by -27 +- 2 ppm, and five 0.04 um bins change by 200 to 1000 ppm.

## Extracting the spectra

Box and optimal extraction (`ts.jwst.stage2`) both work on the step's rates. On WASP-39 b PRISM (20,494
integrations) optimal extraction gives the depths of the box sum within 13 ppm from 0.7 to 2.7 µm, and errors per
bin of 0.78 (3-4 µm) and 0.59 (4-5.3 µm) times those of the sum. Its weights must not follow the pixels' own
variances: near saturated pixels that made the depths up to 230 ppm too deep (see {doc}`optimal-extraction`).

## Test on WASP-39 b PRISM

The full exposure, with the package calling each `calwebb_detector1` step
(`validation/wasp39/wasp39_prism_chresp.sh`), matches SOSS order 1 to about 175 ppm rms, against
696 ppm with the CRDS linearity and saturation files. With the rates from [read weights](ramp-fitting.md) the rms is
about 134 ppm.

Both runs first came out about 100 ppm deeper than the research pipeline (version 4). Most of that was the
light-curve fit, not the detector steps. The flux settles by a few hundred ppm over the first hours of the exposure; a
straight-line baseline cannot follow that, so the line sits too high during the transit and the depth comes out too large.
Version 4 fits a line plus a slow exponential. With the same baseline here (`wasp39_spectrum.py --baseline settling`):

| White-light depth (ppm) | line | line + settling | parabola |
|---|---|---|---|
| optimal, JWST ramp fit | 21335 ± 14 | 21265 ± 12 | 21224 ± 16 |
| optimal, read weights | 21346 ± 15 | 21240 ± 12 | 21198 ± 15 |
| the same, with the pedestal and level of 2026-12-22 | 21341 ± 15 | 21239 ± 12 | 21197 ± 15 |

The optimal, read-weighted spectrum then agrees with version 4's plain sum to within about 40 ppm in every band from
0.6 to 2.7 µm, and about 70 ppm from 2.7 to 4.2 µm.

The settling term fits best of the three, but the parabola is 40 ppm shallower, so the baseline alone leaves
an uncertainty of about that size on the absolute depth. Numbers and figure:
`validation/wasp39/wasp39_baseline_compare.py`.

Beyond 4.2 µm the package was at first deeper than version 4. Compared like for like (both optimal, one light curve
from 4.2 to 5.3 µm, the same limb darkening) the difference was +85 ± 21 ppm. The edge-column pedestal held starlight
and took about 0.4 DN per group too much from every pixel, which counts where the star is faint. With the pedestal
measured away from the trace (`trace_radius`) and a level per column fitted together with the flux
(`fit_background`), it is +16 ± 17 ppm, and the scatter against G395H NRS2 falls from 273 to 189 ppm. That level is a
mixture of starlight, 1/f noise and sky: see {ref}`the study still to do <backgrounds-to-do>`.

## Test on TRAPPIST-1 h PRISM

GO 1981 observation 53, a visit not used in the training, through the package from the uncal files. Reference: version 4
of the research code on the same visit (plain sum). Package minus version 4, in ppm:

| band (µm) | box, JWST ramp fit | optimal, JWST ramp fit | box, read weights | optimal, read weights |
|---|---|---|---|---|
| 0.6–0.9 | −136 ± 68 | −52 ± 61 | −83 ± 67 | −27 ± 60 |
| 0.9–1.3 | +11 ± 18 | −5 ± 17 | +15 ± 14 | −4 ± 14 |
| 1.3–2.0 | −26 ± 19 | −15 ± 19 | +2 ± 17 | +7 ± 18 |
| 2.0–2.7 | +5 ± 19 | −8 ± 21 | +3 ± 18 | −19 ± 20 |
| 2.7–3.5 | −5 ± 31 | −12 ± 28 | +31 ± 30 | +36 ± 28 |
| 3.5–4.2 | −29 ± 35 | −18 ± 30 | +18 ± 34 | −32 ± 29 |
| 4.2–5.3 | +82 ± 64 | +28 ± 56 | +135 ± 63 | +43 ± 57 |

- No band differs by more than 2.2σ and none of the 131 bins by more than 3σ. The mean over all bins is within 12 ppm
  (± 10) in all four.
- Optimal extraction with read weights has 0.57 to 0.80 of version 4's scatter beyond 2.7 µm, and up to 1.04 of it from
  0.9 to 2.7 µm.
- This tests the package against our own earlier code, not against another instrument.
- Before the rule for pixels whose level is not their charge, the bin at 1.68 µm was 165 to 252 ppm shallow (~5σ).
  Without that pixel, its column has an error about 2.5 times larger.

To repeat: `validation/prism_multi/trappist1_chresp.sh`, then `trappist1_chresp_compare.py`.

## Pending tests

- **Training levels built with the pipeline's `refpix`** for new modes, so reference files follow
  the pipeline's convention from the start.
- **Clamps outside the CRDS low band.** Measure clamps on the sky in SUB2048 columns below about 740 (G395H archive ramps) and check that CRDS / 0.9623 predicts them; until then the calibration-limit file is for PRISM SUB512 only.
