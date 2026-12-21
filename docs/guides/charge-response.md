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

## Pending tests

- **Per segment against whole exposure.** Correct one multi-segment exposure both ways and
  compare the light curves. Look for a break in flux at the segment boundaries, in the white
  light curve and in the columns whose pixels sit near the 50 kDN ceiling. WASP-39 b PRISM
  (four segments) is the first case.
- **Full `calwebb_detector1` run** with the step in place.
- **Training levels built with the pipeline's `refpix`** for new modes, so reference files follow
  the pipeline's convention from the start.
- **Clamps outside the CRDS low band.** Measure clamps on the sky in SUB2048 columns below about 740 (G395H archive ramps) and check that CRDS / 0.9623 predicts them; until then the calibration-limit file is for PRISM SUB512 only.
