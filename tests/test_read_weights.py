"""Rates from the zero group and the group differences with weights calibrated on transits."""
import numpy as np
import pytest

from transitspectroscopy.core.charge_response import ChargeResponse
from transitspectroscopy.core.ramps import validate_selection
from transitspectroscopy.core.read_weights import (ReadErrors, prepare_read_weights, read_weights, reset_level,
                                                    smooth_level, weight_sources, weighted_rates, zero_group_ratio)

NG, NR, NC, RATIO = 5, 20, 60, 0.95


def errors(**changes):
    kw = dict(zero_knots=(0, 1e4, 3e4), zero_own=(0, 1e-4, 3e-3), zero_region=(0, 1e-3, 2e-3),
              group_knots=(0, 2e4, 5e4), group_own=(1e-3, 2e-3, 3e-2), group_region=(1e-4, 1e-3, 2e-2),
              bias_sd=10., bias_mean=2., noise_scale=0.8, noise_scale_zero=2.)
    return ReadErrors(**dict(kw, **changes))


def light(peak=9e3):
    """DN per group: a trace over the middle columns, none in the outer twenty of each side"""
    r = np.arange(NR)[:, None]
    cols = np.where((np.arange(NC) >= 20) & (np.arange(NC) < 40), np.linspace(0.3, 1, NC), 0)
    return peak*np.exp(-0.5*((r - 9.4)/1.1)**2)*cols[None]


def ramps(F):
    """corrected ramps (..., ng, nr, nc) of light F (..., nr, nc): the zero group holds RATIO of a group"""
    return (RATIO + np.arange(NG))[:, None, None]*F[..., None, :, :]


def flags(F, limit=3e4):
    past = ramps(F) >= limit
    return past, past.any(0)


def prepared(F, **options):
    X = ramps(F)
    flagged, sources = flags(F)
    grown = flagged.copy()
    m = ChargeResponse(curve=(), flows={})
    grown |= m.spill_guard(flagged)
    return prepare_read_weights(X, X, grown, sources, errors(), 0.02, 4e3, **options), grown


def test_reference_file_round_trip(tmp_path):
    e = errors(metadata=dict(training='two stars'))
    e.save(tmp_path/'e.fits')
    assert ReadErrors.load(tmp_path/'e.fits') == ReadErrors(**{k: tuple(map(float, v)) if isinstance(v, tuple) else v
                                                              for k, v in vars(e).items()})
    ChargeResponse(curve=(), flows={}).save(tmp_path/'c.fits')
    with pytest.raises(ValueError, match='not a read-error'):
        ReadErrors.load(tmp_path/'c.fits')
    with pytest.raises(ValueError, match='increase'):
        errors(zero_knots=(0, 0, 1))
    with pytest.raises(ValueError, match='one finite'):
        errors(group_own=(0, 1))


def test_zero_group_ratio_and_its_failure():
    X = ramps(light())
    assert zero_group_ratio(X, X) == pytest.approx(RATIO)
    with pytest.raises(ValueError, match='zero_ratio'):
        zero_group_ratio(X*10, X*10)


def test_pixels_near_a_flagged_one_take_the_brightest_ones_levels():
    zero = np.arange(100.).reshape(10, 10)
    src = np.zeros((10, 10), bool)
    src[4, 4] = src[6, 5] = True
    rr, cc, region = weight_sources(zero, src)
    assert (rr[5, 4], cc[5, 4]) == (6, 5)                           # both in reach: the brighter
    assert (rr[2, 3], cc[2, 3]) == (4, 4) and region[2, 3]
    assert (rr[4, 7], cc[4, 7]) == (4, 7) and not region[4, 7]      # two columns away: its own


def test_weights_of_one_pixel_by_hand():
    X = np.array([5e3, 1.5e4, 2.5e4])[:, None, None]
    e, depth, lev = errors(), 0.02, 4e3
    w = read_weights(X, X, np.zeros((3, 1, 1), bool), np.zeros((1, 1), bool), e, depth, lev, ratio=1.0)[:, 0, 0]
    var0 = (depth*5e-5*5e3)**2 + 0.8*2*(27**2 + 5e3)/lev + depth**2*(10**2 + 2**2)
    var1 = (depth*1.75e-3*1e4)**2 + 0.8*(2*49 + 1e4)/lev
    var2 = (depth*(2e-3 + 2.8e-2/6)*1e4)**2 + 0.8*(2*49 + 1e4)/lev
    expect = 1/np.array([var0, var1, var2])
    np.testing.assert_allclose(w, expect/expect.sum(), rtol=1e-10)


def test_a_unit_shares_weights_and_drops_flagged_reads():
    F = light()
    st, grown = prepared(F)
    w = st.weights
    past, src = flags(F)
    c = 38
    r = np.where(src[:, c])[0]
    assert len(r) == 1                                              # one flagged pixel, two neighbours each side
    rows = np.arange(r[0] - 2, r[-1] + 3)
    unit = w[:, rows, c]
    np.testing.assert_allclose(unit, unit[:, :1]*np.ones(len(rows)))
    assert (w[grown] == 0).all() and (unit[0] > 0).all()
    np.testing.assert_allclose(w.sum(0), 1)


def test_steady_light_gives_its_rate_and_a_transit_its_depth():
    F = light()
    st, _ = prepared(F)
    X = np.stack([ramps(F), ramps(F*0.98)])
    out = weighted_rates(X, st)
    np.testing.assert_allclose(out['rate'], [F, F*0.98], atol=1e-8)
    assert (out['replaced'] == 0).all()


def test_a_lost_read_does_not_step_the_rate():
    F = light()
    st, _ = prepared(F)
    X = ramps(F)
    X[0] *= 1.03                                                    # the zero group reads 3 % high in every integration
    st, _ = prepared(F)
    st.expected[0] *= 1.03                                          # as its median ramp shows
    X = np.stack([X, X])
    valid = np.ones(X.shape, bool)
    valid[1, 0, 9, 30] = False                                      # lost in the second integration
    valid[1, :, 9, 25] = False                                      # nothing left
    out = weighted_rates(X, st, valid)
    # differences after the zero group also carry its excess here; the two integrations must agree all the same
    st.expected[1] = X[0, 1] - X[0, 0]
    out = weighted_rates(X, st, valid)
    assert out['rate'][1, 9, 30] == pytest.approx(out['rate'][0, 9, 30], rel=1e-12)
    assert out['replaced'][1, 9, 30] == pytest.approx(st.weights[0, 9, 30])
    assert np.isnan(out['rate'][1, 9, 25]) and np.isfinite(out['rate'][0, 9, 25])


def test_reset_drift_is_measured_on_faint_columns_and_removed():
    F = light()
    st, _ = prepared(F)
    assert st.faint[:, 8:20].all() and not st.faint[:, :8].any() and not st.faint[:, 20:40].any()
    drift = np.linspace(-12, 12, 40)[:, None]*np.linspace(0.5, 1, NR)[None]
    X = ramps(F)[None] + drift[:, None, :, None]
    level = reset_level(X, st.faint) - st.reset
    np.testing.assert_allclose(level, drift, atol=1e-8)
    np.testing.assert_allclose(weighted_rates(X, st, drift=level)['rate'], np.broadcast_to(F, (40, NR, NC)), atol=1e-7)
    # parts of an exposure measure the same level: the zero point is the median ramp's, not their own
    np.testing.assert_allclose(reset_level(X[:7], st.faint) - st.reset, level[:7])
    X[3, 0, :, 10] = np.nan
    np.testing.assert_allclose(reset_level(X, st.faint) - st.reset, level, atol=1e-8)
    s = smooth_level(level, 5)
    np.testing.assert_allclose(s[10], level[8:13].mean(0))
    np.testing.assert_allclose(s[0], level[:3].mean(0))


def test_zero_groups_that_are_not_light_are_left_out():
    F = light()
    X = ramps(F)
    X[:, 5, 12] += 5e3                                              # a pixel whose reset is off, not light
    none = np.zeros(X.shape, bool)
    st = prepare_read_weights(X, X, none, none[0], errors(), 0.02, 4e3)
    assert st.guarded[5, 12] and st.guarded.sum() == 1 and st.weights[0, 5, 12] == 0
    assert st.weights[:, 5, 12].sum() == pytest.approx(1)


def test_variances_match_simulated_noise():
    rng = np.random.default_rng(3)
    F = light()
    st, _ = prepared(F)
    gain, rn, reset = 1.5, 6.0, 20.0
    n = 3000
    r, c = 9, 34
    st = type(st)(st.weights[:, r:r + 1, c:c + 1], st.expected[:, r:r + 1, c:c + 1], st.ratio, st.faint[:1, :1],
                  st.reset[:1], st.guarded[:1, :1])
    f = F[r, c]
    q = np.concatenate([rng.poisson(RATIO*f*gain, (n, 1)), rng.poisson(f*gain, (n, NG - 1))], 1).cumsum(1)/gain
    X = (q + reset*rng.normal(size=(n, 1)) + rn*rng.normal(size=(n, NG)))[..., None, None]
    out = weighted_rates(X, st, gain=gain, read_noise=rn, reset_noise=reset)
    var = np.median(out['var_poisson'] + out['var_rnoise'])
    assert out['rate'].var() == pytest.approx(var, rel=0.1)


def test_option_validation():
    validate_selection('read_weights', dict(errors='e.fits', depth=0.02, leverage=100.))
    with pytest.raises(ValueError, match='needs'):
        validate_selection('read_weights', dict(errors='e.fits'))
    with pytest.raises(ValueError, match='Unknown'):
        validate_selection('read_weights', dict(errors='e.fits', depth=0.02, leverage=1., sigma=3))
    X = ramps(light())
    none = np.zeros(X.shape, bool)
    with pytest.raises(ValueError, match='depth'):
        read_weights(X, X, none, none[0], errors(), 0., 4e3, 1.)


def test_the_jwst_layer_fits_a_corrected_ramp():
    models = pytest.importorskip('stdatamodels.jwst.datamodels')
    from stdatamodels.jwst.datamodels import dqflags
    from transitspectroscopy.jwst_references import charge_response_step, prepare_charge_response
    from transitspectroscopy.ramp_fitting import fit_read_weights
    sat, dnu, jump = (dqflags.pixel[n] for n in ('SATURATED', 'DO_NOT_USE', 'JUMP_DET'))
    F = light()
    data = np.repeat(ramps(F)[None], 6, 0).astype(np.float32)
    data[4] *= 0.98
    gdq = np.where(data[:1] >= 3e4, sat, 0).astype(np.uint8).repeat(6, 0)
    gdq[2, 2, 9, 25] = jump
    data[2, 2:, 9, 25] += 500                                       # the jump itself
    pdq = np.zeros((NR, NC), np.uint32)
    pdq[3, 30] = dnu
    r = models.RampModel(data=data, groupdq=gdq, pixeldq=pdq)
    r.meta.subarray.xstart, r.meta.subarray.ystart = 1, 1
    r.meta.exposure.group_time, r.meta.exposure.nframes = 0.25, 1
    m, st = prepare_charge_response([r], ChargeResponse(curve=(), flows={}))
    r = charge_response_step(r, m, st)
    options = dict(errors=errors(), depth=0.02, leverage=4e3, gain=1.0, read_noise=7.0)
    rate, rateints, d = fit_read_weights(r, st, charge_response=m, **options)
    expect = np.repeat(F[None], 6, 0)/0.25
    expect[4] *= 0.98
    expect[:, 3, 30] = np.nan
    np.testing.assert_allclose(rateints.data, expect, rtol=1e-4, atol=1e-2)
    assert (rateints.dq[:, 3, 30] & dnu).all() and rateints.dq[2, 9, 25] & jump and not rateints.dq[1, 9, 25]
    assert d['provenance']['zero_ratio'] == pytest.approx(RATIO, rel=1e-5)
    assert np.isfinite(rateints.err[:, 9, 25]).all() and rateints.meta.cal_step.ramp_fit == 'COMPLETE'
    with pytest.raises(ValueError, match='needs the charge-response step'):
        fit_read_weights(r, None, **options)
