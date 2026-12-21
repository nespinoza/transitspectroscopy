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

`extraction_options` also takes `profile_integrations=N`, to fit the profile of only `N`
integrations (evenly spaced; faster and lighter on memory for long series), and `profile=P`, a
fixed profile. When an exposure is extracted in parts, give all of them the traces and the
`spectra['P']` of one part (and its `spectra['weight_variance']`, as `weights`): separately fitted
profiles differ by their noise, and the flux would step between the parts. Spectra cached in
`pipeline_outputs` by an earlier version are reused as they are: delete them to extract again.

For a profile trained once and reused across a whole time series as the trace moves, see
{doc}`shared-profile`. A worked example comparing box, polynomial and GP extraction is in
{doc}`../tutorials/optimal-extraction`.
