# Optimal extraction

`transitspectroscopy` implements the optimal-extraction algorithm of
[Marsh (1989)](https://ui.adsabs.harvard.edu/abs/1989PASP..101.1032M): a spatial profile
`P` is fitted to the data, and each column's flux is the profile-weighted, inverse-variance
weighted sum of its pixels.

## Polynomial profiles (default)

The default profile model follows Marsh: the spatial profile is described by a set of
components spaced `polynomial_spacing` pixels apart along the cross-dispersion direction,
each varying smoothly along the dispersion direction as a polynomial with
`polynomial_order` **terms** (maximum degree `polynomial_order - 1`).

```python
from transitspectroscopy import spectroscopy

spectrum, P = spectroscopy.getOptimalSpectrum(
    data, centroids, aperture_radius=7, ron=5., gain=1., nsigma=8.,
    polynomial_spacing=1., polynomial_order=3,
    data_variance=variance, return_P=True,
)
column, flux, inverse_variance = spectrum
```

`centroids` holds one trace position per detector column. If `data_variance` is given it
is used as the pixel variance; otherwise the variance is modelled from `ron` and `gain`.
Masked pixels are marked with `-9999` in `data`. To speed up a time series, fit `P` once
(`getP`) and pass it to `getOptimalSpectrum(..., P=P)` for every integration.

### Masked pixels, bright and undersampled spectra

A masked pixel's light is unknown, not zero. A column with masked pixels is normalized by its
measured light divided by the fraction of the fitted profile that its valid pixels cover, so
its profile and its flux are those of the full column. (A box sum loses the masked light.)

On a nearly flat trace, components spaced more finely than a pixel cannot all be told apart.
When the profile's normal equations are singular for this reason, the smallest solution among
those that fit equally well is used, instead of rounding noise.

Both apply to the NumPy implementation. The C module, if installed, is what `backend='auto'`
uses: choose `backend='python'` for frames with masked pixels in the spectrum or a flat trace.

## Backends

`backend='auto'` (default) uses the original C implementation if a compiled `Marsh` module
is installed, and the NumPy/SciPy implementation otherwise. `backend='python'` forces the
NumPy implementation, which reproduces the C results within tested tolerances (see
`tests/README.md`). `backend='c'` requires the C module.

## Gaussian-process profiles (experimental)

`profile_method='gp'` replaces the polynomials along the dispersion direction with a
Gaussian process with a Matérn kernel and an inducing-point approximation:

```python
spectrum = spectroscopy.getOptimalSpectrum(
    data, centroids, 7, 5., 1., 8., 1., 3, data_variance=variance,
    profile_method='gp',
    gp_options={'kernel': 'matern32', 'length_scale': 20., 'n_inducing': 16},
)
```

Hyperparameters are fixed by the caller. Negative predictions are clipped and each column is
normalized. Only complete, valid aperture columns train the profile. The returned errors are
conditional on the fitted profile: they exclude the GP profile uncertainty and
cross-column covariance. GP selection is always explicit.

## In `ts.jwst.stage2`

`stage2(..., optimal_extraction=True)` accepts `extraction_backend`, `profile_method`,
`gp_options` and `extraction_options` (`polynomial_spacing`, `polynomial_order`, `nsigma`).
Non-default extraction settings are cached under distinct file names.

Pixels masked by `mask_dq` (or NaN) are treated as unknown throughout:

- **Trace.** They do not enter the cross-correlation. Taken as zeros, a few saturated core pixels
  pull the trace to a neighbouring row. Columns with more than 2% of the light around the
  trace masked do not guide the smooth trace, which is interpolated over them.
- **Profile.** One profile, the median over integrations, extracts the whole series. A profile
  smooth along the dispersion direction misses some pixels of an undersampled spectrum by the same
  amount in every integration. Where that misfit is close to `nsigma`, the pixel would be rejected in
  some integrations only, and the flux of its column would jump. `core.extraction.correct_profile`
  measures the constant misfit over the series and puts it in the profile.

- **Weights.** Charge that spills from a saturated core pixel lands on its neighbours. A sum over the
  column conserves it, but only if all of those pixels count equally. Their own variances do not
  count them equally: the saturated pixel keeps fewer groups, so it is noisier for its light and the
  wings get up to several times its weight. Out of transit more charge has moved into the wings than
  in transit, so the spectrum gets too deep (WASP-39 b PRISM: about 200 ppm at 1.0-1.3 µm). The
  default, `weights='light'`, describes the variances of each column as `r + k × light`
  (`core.extraction.light_variance`) and takes the weights from that. Where photon noise dominates,
  the weights are even, as in a sum; where read noise dominates, they are the optimal ones. Outlier
  rejection and errors still use the pixels' own variances. `weights='variance'` restores the usual
  weights; the C backend and GP profiles always use those unless told otherwise.
- **Level per column.** A level that is left under the spectrum does not get fainter in transit, so it
  dilutes the transit (or, if too much was subtracted, exaggerates it): the relative error of the depth is
  the level in the aperture over the starlight in it. With `fit_background=True` (default for NIRSpec PRISM), each
  column of each integration is fitted by `flux × profile + level`, with one level for all of its rows,
  also those beyond the aperture. The weights of the flux then sum to zero along the column, so
  whatever is even along it does not enter the flux. The fitted levels are returned in
  `spectra['background']`. They hold more than the sky: see {ref}`the open point below <backgrounds-to-do>`.
  Box extraction does not do this, nor do the C backend, GP profiles and shared profiles.

`extraction_options` also takes `profile_integrations=N`, to fit the profile of only `N`
integrations (evenly spaced; faster and lighter on memory for long series), and `profile=P`, a
fixed profile. When an exposure is extracted in parts, give all of them the traces and the
`spectra['P']` of one part (and its `spectra['weight_variance']`, as `weights`): separately fitted
profiles differ by their noise, and the flux would step between the parts. Spectra cached in
`pipeline_outputs` by an earlier version are reused as they are: delete them to extract again.

For a profile trained once and reused across a whole time series as the trace moves, see
{doc}`shared-profile`. A worked example comparing box, polynomial and GP extraction is in
{doc}`../tutorials/optimal-extraction`.

(backgrounds-to-do)=
## To do: a study of the backgrounds

```{important}
The level that `fit_background` removes is **not a measurement of the sky**. It is most likely a mixture of
starlight, 1/f noise and background, taken out together. This is a stopgap that works for WASP-39 b, not the
final treatment.
```

What is mixed in the level of a column:

| Part | Along the column | With wavelength | In time |
|---|---|---|---|
| Sky (zodiacal light, thermal) | a box: even over the ~15 rows of the slit, dark outside | smooth, grows to the red | constant |
| 1/f noise | even | random from column to column | random, mean zero |
| Wings of the PSF, scattered starlight | falls away from the trace | follows the star | **transits with the star** |
| Pedestal of the detector | even | even | random, mean zero |

Why it matters:

- **Leaving the sky in** dilutes the transit by sky / starlight in the aperture. The larger the depth, the larger the
  error in ppm, and for some targets the sky is a large part of the counts in the red. For targets that
  need the highest precision, likely TRAPPIST-1, even a small sky matters.
- **Taking starlight out** as if it were sky is an error too. If the wings transit like the star,
  the depth survives, but the flux and the noise do not come out quite right. Where the wings do not
  follow the star exactly, the depth moves.

What the level looks like in WASP-39 b's PRISM data (one bright star, after the pedestal and 1/f steps): it follows the
starlight, with a peak of 4 DN/s per pixel near 1.2 µm (0.04 % of the flux in the aperture) and
nothing above 0.3 DN/s from 2 to 5.3 µm. No sky growing to the red is seen there, so this target cannot
test how well a sky is removed; one with a faint star or a high background is needed.

**Does the 1/f step make a constant sky transit?** Its templates scale every pixel by the white-light curve. A constant
sky in the pixels that measure the 1/f level is then taken for a level that changes in transit, and after the correction
the sky in the ramps follows the white light. Whether this happens depends on where the sky falls:

- **NIRSpec: no.** The slit lets the sky through over about 15 rows (8 to 22 of SUB512), and the 1/f
  pixels lie outside it, with less than 1.5 % of the slit's sky (measured for PRISM on the blank-sky visits below; for the
  gratings, whose 1/f pixels start 6 rows from the trace, it is expected from the same slit but not measured).
- **NIRISS/SOSS: yes, until 2026-12-22.** There is no slit and the sky is everywhere. The step now
  holds the fitted background constant; see {doc}`soss`.

The place to separate them is the optimal extraction itself: the model of a column should be the star's profile
*with its wings*, plus a sky with a known shape. A proposal:

1. Model the rates as `flux(t, λ) × profile(row, λ) + sky(λ) × slit(row) + noise(t, λ)`, with a profile that reaches to
   the edges of the subarray and `slit(row)` measured on blank sky.
2. `sky(λ)` is constant in time and smooth in wavelength . Two things separate it from
   the rest: **in transit the wings get fainter and the sky does not**, and **the sky stops at the ends of the slit while
   1/f noise and pedestal do not**. The present fit uses a level that is even over the whole aperture (10 rows each side),
   which is wrong in the outer rows. Start from
   the zodiacal and thermal model of the JWST background tool for the target and date, as a prior.
3. `noise(t, λ)` has mean zero over the exposure, with the measured size of the 1/f noise as a prior, so
   it cannot absorb either of the other two.
4. Measure the profile together with the sky. At present the level is also in the measured profile. That does not
   change the depth of a joint fit, but it does feed the outlier rejection where the level is many
   times the noise of a pixel.
5. Test on targets with little and much sky, and by putting a known sky into real data and recovering the depth.

**Data to start from: the background calibration programs.** CAL 4464 (PI Manjavacas) and CAL 6635 (PI Nikolov), both
titled "BOTS background characterization", observed blank sky through S1600A1, the slit of the time series, with PRISM
and G395H. With no star in the slit they show the sky alone:

| Program | Target name | Date | PRISM/CLEAR exposure |
|---|---|---|---|
| 4464, obs 2 | LAT90 | 2024-03-27 | NRSRAPID, 50 groups, 4 integrations |
| 4464, obs 1 | ECLIPTIC-RA00 | 2024-07-07 | the same |
| 6635, obs 2 | LAT90 | 2024-08-18 | the same |
| 6635, obs 1 | ECLIPTIC-RA00 | 2024-11-25 | the same |

What they show (`validation/prism_multi/background_fetch.py` and `background_look.py`; rate images cut to SUB512):

- **Where the sky falls.** Rows 8 to 22, even to a few per cent, with partly lit rows at each end. Rows 0 to 6 and 24 to
  28 are dark (0.08 DN/s or less). Rows 29 to 31 see the next slit, at about a quarter of the level.
- **How bright it is**, in DN/s per pixel inside the slit:

  | Visit | 1.0-1.5 µm | 1.5-2.5 | 2.5-3.5 | 3.5-4.5 | 4.5-5.2 |
  |---|---|---|---|---|---|
  | ECLIPTIC-RA00, 2024-07-07 | 4.9 | 2.0 | 0.69 | 0.60 | 1.14 |
  | ECLIPTIC-RA00, 2024-11-25 | 4.3 | 1.7 | 0.57 | 0.47 | 0.91 |
  | LAT90, 2024-08-18 | 2.1 | 0.86 | 0.30 | 0.32 | 0.65 |

- **One curve times an amplitude does not describe all visits.** The zodiacal light in the blue changes by 2.3 between
  them and the rise in the red by 1.8, so at least two parts are needed.
- **LAT90 of 2024-03-27 is not blank**: there is a bright source in the slit. It is left out.
- **What it does to a depth.** For a sky like these, sky / starlight in the aperture of WASP-39 b is 0.01 to 0.05 % at
  0.6-3.5 µm and 0.3 to 0.5 % at 4.5-5.2 µm. Left in, it would make the 2.1 % depth about 80 ppm too shallow at 5 µm and
  less than 10 ppm below 3.5 µm. For TRAPPIST-1 it is at most a few ppm over most of the range.

Still open: how well the JWST background tool predicts each visit, and G395H.

They use the ALLSLITS subarray, not SUB512: the 1/f noise and the reference pixels differ, so the sky carries over to
the time series, but the noise does not.
