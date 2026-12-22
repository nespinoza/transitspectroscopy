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

## Pending tests

- **Training levels built with the pipeline's `refpix`** for new modes, so reference files follow
  the pipeline's convention from the start.
- **Clamps outside the CRDS low band.** Measure clamps on the sky in SUB2048 columns below about 740 (G395H archive ramps) and check that CRDS / 0.9623 predicts them; until then the calibration-limit file is for PRISM SUB512 only.
