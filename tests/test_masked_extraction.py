"""Tracing and optimal extraction with masked core pixels, on a nearly flat, undersampled, bright trace.

This is the case of NIRSpec PRISM rates with saturated pixels: the flagged pixels hold much of a column's light,
the trace barely crosses pixels (so components finer than a pixel are degenerate), and the noise is small."""
import numpy as np
import pytest
from scipy.special import ndtr

from transitspectroscopy import utils
from transitspectroscopy.core.extraction import correct_profile, light_variance, marsh_optimal
from transitspectroscopy.core.profiles import fit_marsh_profile
from transitspectroscopy.core.tracing import bridge_masked_columns, trace_coverage, trace_spectrum

NR, NC, RADIUS, SPACING = 32, 300, 10, 0.1
SETUP = dict(ron=1.0, gain=1.0, nsigma=10, polynomial_spacing=SPACING)


@pytest.fixture(scope='module')
def scene():
    """profile, flux, trace, and a mask over core pixels: a block of columns and single pixels"""
    x = np.arange(NC)
    trace = 14.6 + 0.3*x/NC
    width = 0.6 + 0.5*x/NC
    edges = np.arange(NR + 1)[:, None] - 0.5
    profile = np.diff(0.93*ndtr((edges - trace)/width) + 0.07*ndtr((edges - trace)/3.0), axis=0)
    profile /= profile.sum(0)
    flux = 2e5*np.exp(-((x - 100)/90.0)**2) + 5e3
    mask = np.zeros((NR, NC), dtype=bool)
    mask[14, 60:90] = True
    mask[15, 70:80] = True
    mask[[15, 14, 16], [150, 200, 250]] = True
    return dict(x=x, trace=trace, profile=profile, flux=flux, mask=mask)


def frames(scene, number, seed=1):
    rng = np.random.default_rng(seed)
    model = scene['profile']*scene['flux']
    variance = model/20.0 + 4.0
    data = model + rng.normal(size=(number,) + model.shape)*np.sqrt(variance)
    data[:, scene['mask']] = -9999
    return data, variance


def fit(scene, data, variance):
    return fit_marsh_profile(data, scene['trace'], RADIUS, SETUP['ron'], SETUP['gain'], SETUP['nsigma'], SPACING, 3,
                             variance=variance)


def extract(scene, data, variance, profile):
    return marsh_optimal(data, scene['trace'], RADIUS, SETUP['ron'], SETUP['gain'], SETUP['nsigma'], SPACING, profile,
                         variance=variance)[1]


def test_masked_core_pixels_do_not_bias_profile_or_flux(scene):
    data, variance = frames(scene, 1)
    profile = fit(scene, data[0], variance)
    np.testing.assert_allclose(profile.sum(0), 1.0)
    masked = scene['mask'].any(0)
    # The model gives the light of the masked pixels; before, the fit failed or took them as zero:
    lost = np.where(scene['mask'], scene['profile'], 0).sum(0)
    assert lost[masked].max() > 0.6
    found = np.where(scene['mask'], profile, 0).sum(0)
    np.testing.assert_allclose(found[masked], lost[masked], atol=0.01)
    ratio = extract(scene, data[0], variance, profile)/scene['flux']
    assert np.abs(ratio[~masked] - 1).max() < 0.015
    assert np.abs(ratio[masked] - 1).max() < 0.01


def test_constant_misfit_is_not_an_outlier(scene):
    data, variance = frames(scene, 60)
    smooth = fit(scene, data[0], variance)
    row, column = 15, 100
    # An observed profile with one pixel off the smooth one, near the rejection threshold:
    # (the flux fitted with the pixel in absorbs part of the misfit, and its error is in the threshold)
    weight = scene['profile'][:, column]**2/variance[:, column]
    share = weight[row]/weight.sum()
    shift = 10*np.sqrt(variance[row, column])*(1 + np.sqrt(share))/(1 - share)
    data[:, row, column] += shift

    class Frames:
        def __len__(self):
            return len(data)

        def __call__(self, i):
            return data[i], variance

    corrected = correct_profile(smooth, Frames(), scene['trace'], RADIUS, SPACING)
    np.testing.assert_allclose(corrected.sum(0), 1.0)
    before = np.array([extract(scene, d, variance, smooth)[column] for d in data])
    after = np.array([extract(scene, d, variance, corrected)[column] for d in data])
    expected = 1/np.sqrt(weight.sum())
    assert before.std() > 2*expected                             # the pixel goes in and out of the rejection
    assert after.std() < 1.3*expected
    np.testing.assert_allclose(after.mean(), scene['flux'][column] + shift, rtol=2e-3)

    # A real outlier in one integration does not enter the profile, and is still rejected:
    data[7, 15, 120] += 0.5*scene['flux'][120]
    again = correct_profile(smooth, Frames(), scene['trace'], RADIUS, SPACING)
    np.testing.assert_allclose(again[:, 120], corrected[:, 120], atol=2e-3)
    assert abs(extract(scene, data[7], variance, again)[120]/scene['flux'][120] - 1) < 0.02

    # Too few integrations to tell the two apart:
    data = data[:4]
    assert correct_profile(smooth, Frames(), scene['trace'], RADIUS, SPACING) is smooth


def trace(scene, image, flags):
    x, y = trace_spectrum(image, flags, xstart=5, ystart=15, xend=NC - 5, y_tolerance=5, method='convolve',
                          ccf_function='gaussian', ccf_parameters=[0., 1.7])
    return np.asarray(x, dtype=int), y


def test_trace_with_masked_core(scene):
    data, _ = frames(scene, 1)
    image = np.where(scene['mask'], 0.0, data[0])
    none = np.zeros(image.shape, dtype=int)
    x, reference = trace(scene, scene['profile']*scene['flux'], none)
    wrong = trace(scene, image, none)[1]
    y = trace(scene, image, scene['mask'].astype(int))[1]
    assert np.abs(wrong - reference).max() > 1.0                 # masked pixels taken as zeros
    coverage = trace_coverage(~scene['mask'], x, y, 1.7)
    unmasked = ~scene['mask'].any(0)[x]
    np.testing.assert_array_equal(coverage[unmasked], 1.0)
    np.testing.assert_array_equal(y[unmasked], wrong[unmasked])  # unchanged without masks
    bridged = bridge_masked_columns(x, y, coverage)
    smooth = utils.fit_spline(x, bridged, nknots=8)[1]
    assert np.abs(smooth - reference).max() < 0.1


def test_bridge_keeps_the_trace_when_little_is_left():
    x, y = np.arange(20), np.linspace(3, 4, 20)
    np.testing.assert_array_equal(bridge_masked_columns(x, y, np.ones(20)), y)
    np.testing.assert_array_equal(bridge_masked_columns(x, y, np.r_[np.ones(3), np.zeros(17)]), y)


def test_light_weights_conserve_moved_charge(scene):
    """Saturated core pixels keep one group difference and lose some charge to their neighbours, more so for more
    light. The sum over the column has the depth of the transit, and so must the optimal spectrum."""
    depth, columns = 0.02, np.arange(60, 140)
    light = scene['profile']*scene['flux']
    variance = light/20.0 + 4.0
    core = np.argmax(scene['profile'], axis=0)
    variance[core[columns], columns] *= 4.0                      # one group difference of four

    def frame(level):
        image = level*light
        moved = 0.05*level*image[core[columns], columns]         # grows faster than the light
        image[core[columns], columns] -= moved
        for step in (-3, 3):
            image[core[columns] + step, columns] += moved/2
        return image

    out, transit = frame(1.0), frame(1.0 - depth)
    np.testing.assert_allclose(1 - transit.sum(0)/out.sum(0), depth)

    class Frames:
        def __len__(self):
            return 20

        def __call__(self, i):
            return out, variance

    profile = out/out.sum(0)
    weights = light_variance(profile, Frames())
    assert np.all(weights > 0)

    def spectrum(image, weight_variance):
        return marsh_optimal(image, scene['trace'], RADIUS, 1.0, 1.0, 0, SPACING, profile, variance=variance,
                             weight_variance=weight_variance)
    own = 1e6*(1 - spectrum(transit, None)[1]/spectrum(out, None)[1] - depth)[columns]
    even = 1e6*(1 - spectrum(transit, weights)[1]/spectrum(out, weights)[1] - depth)[columns]
    assert np.median(np.abs(own)) > 100                          # ppm: the pixels' own variances bias the depth
    assert np.abs(even).max() < 0.1*np.median(np.abs(own))
    # The errors are those of the weighted sum with the pixels' true variances, never below the optimum:
    assert np.all(spectrum(out, weights)[2] <= spectrum(out, None)[2]*(1 + 1e-9))


def test_light_weights_stay_optimal_for_faint_light(scene):
    """Where read noise dominates, the weights are those of the optimal extraction"""
    light = scene['profile']*50.0
    variance = light/20.0 + 100.0
    image = np.where(scene['mask'], -9999, light)

    class Frames:
        def __len__(self):
            return 5

        def __call__(self, i):
            return image, variance

    weights = light_variance(scene['profile'], Frames())
    np.testing.assert_allclose(weights, variance, rtol=1e-3)


def test_fitted_background_keeps_the_depth(scene):
    """A level that is even along the column dilutes the transit of a plain optimal extraction, more so for faint
    columns. Fitted together with the flux, it does not, even if the profile was measured on top of it."""
    depth, columns = 0.02, slice(5, NC - 5)
    level = np.linspace(-5.0, 40.0, NC)
    model = scene['profile']*scene['flux']
    variance = model/20.0 + 4.0
    seen = np.maximum(model + level, 0)                          # the profile holds the level too
    rows = np.arange(NR)[:, None]
    seen = np.where(np.abs(rows - scene['trace']) < RADIUS, seen, 0)
    seen /= seen.sum(0)

    def spectrum(image, profile, nsigma=10, **options):
        return marsh_optimal(image, scene['trace'], RADIUS, 1.0, 1.0, nsigma, SPACING, profile, variance=variance, **options)

    def error(profile, **options):
        out, transit = (spectrum(image, profile, **options)[1] for image in (model + level, (1 - depth)*model + level))
        return 1e6*np.abs(1 - transit/out - depth)[columns]
    true = scene['profile']
    assert error(true).max() > 50
    assert error(true, fit_background=True).max() < 1e-3
    # (without rejection: a level of 20 sigma in the profile is a misfit that the rejection sees)
    assert error(seen, nsigma=0, fit_background=True).max() < 1e-3
    result = spectrum(model + level, true, fit_background=True)
    assert result.shape == (4, NC)
    np.testing.assert_allclose(result[1, columns], scene['flux'][columns], rtol=1e-4)
    np.testing.assert_allclose(result[3, columns], level[columns], atol=0.5)
    # An outlier beyond the aperture does not move the level, nor do masked pixels:
    image = model + level
    image[1, 100], image[28, 200] = 1e5, -9999
    np.testing.assert_allclose(spectrum(image, true, fit_background=True)[1, columns], result[1, columns], rtol=1e-5)
    # The errors are those of the measured scatter:
    rng = np.random.default_rng(5)
    noisy = np.array([spectrum(model + level + rng.normal(size=model.shape)*np.sqrt(variance), true, fit_background=True)[1:3]
                      for _ in range(200)])
    ratio = noisy[:, 0].std(0)*np.sqrt(noisy[:, 1].mean(0))
    assert 0.95 < np.median(ratio[columns]) < 1.05


def test_fitted_background_needs_information(scene):
    """With only two valid, equally bright pixels in a column, level and light are the same: no level is fitted"""
    model = scene['profile']*scene['flux']
    image = np.full(model.shape, -9999.0)
    image[[14, 15]] = model[[14, 15]]
    profile = scene['profile'].copy()
    image[[14, 15], 50] = 100.0
    profile[[14, 15], 50] = 0.5
    result = marsh_optimal(image, scene['trace'], RADIUS, 1.0, 1.0, 0, SPACING, profile, variance=np.ones(model.shape),
                           fit_background=True)
    assert result[3, 50] == 0
    np.testing.assert_allclose(result[1, 50], 200.0)


def test_fit_background_is_refused_where_it_is_not_available(scene):
    from transitspectroscopy.config import ExtractionConfig
    from transitspectroscopy.instruments import get_mode
    from transitspectroscopy.spectroscopy import getOptimalSpectrum
    prism = get_mode('nirspec/prism')
    assert prism.extraction_defaults['fit_background']
    for options in ({'backend': 'c'}, {'profile_method': 'gp'}):
        with pytest.raises(ValueError, match='fit_background'):
            ExtractionConfig(optimal_extraction=True, fit_background=True, **options).validate(prism)
    model = scene['profile']*scene['flux']
    with pytest.raises(ValueError, match='fit_background'):
        getOptimalSpectrum(model, scene['trace'], RADIUS, 1.0, 1.0, 10, SPACING, 3, P=scene['profile'],
                           data_variance=model + 4.0, backend='c', fit_background=True)
