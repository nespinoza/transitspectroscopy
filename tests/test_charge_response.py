"""Charge-response correction and calibration limit: the core model, its reference file, and the JWST step."""
import numpy as np
import pytest

from transitspectroscopy import instruments, jwst
from transitspectroscopy.core.calibration_limit import (calibration_limit, clamp_factor, exposure_clamps,
                                                         measure_clamps)
from transitspectroscopy.core.charge_response import (TERMS, ChargeResponse, full_pixels, pixel_light,
                                                       valid_differences)

NR, NC, NG = 20, 16, 5


def trace(peak=30e3, centre=9.6, width=1.1):
    """light per group (nr, nc): a Gaussian trace along the columns, peaking at ``peak`` DN over the ramp"""
    r = np.arange(NR)[:, None]
    cols = np.linspace(0.6, 1.0, NC)
    cols[:3] = cols[-3:] = 0                                       # dark edges: no charge leaves the array
    return (peak/(NG - 1))*np.exp(-0.5*((r - centre)/width)**2)*cols[None]


def ramp(light, nint=1, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    X = np.arange(NG)[None, :, None, None]*light[None, None] + 100.
    return X + noise*rng.normal(size=(nint, NG, NR, NC))


def every_term(seed=2, scale=0.01):
    rng = np.random.default_rng(seed)
    return {n: float(scale*rng.normal()) for n in TERMS}


def test_zero_model_is_the_identity():
    m = ChargeResponse(curve=(), flows={})
    X = ramp(trace())[0]
    st = m.prepare(X, fit_profile=False)
    np.testing.assert_allclose(m.correct(X, st), X)


def test_curve_and_pixel_terms_where_they_apply():
    a = np.zeros((4, 5, 2))
    a[..., 1] = 0.02                                               # +2 % per 10 kDN above 10 kDN
    m = ChargeResponse(curve=(0.1,), flows={}, pixel_knots=(0., 10e3), pixel_coeffs=a,
                       pixel_cap=np.full((4, 5), 30e3), pixel_origin=(102, 203), scale=6e4)
    X = np.full((NR, NC), 40e3)
    Q = m.linearize(X, origin=(100, 200))                          # the window covers rows 2-5, columns 3-7
    base = 40e3*(1 + 0.1*40e3/6e4)
    has = np.zeros((NR, NC), bool)
    has[2:6, 3:8] = True
    np.testing.assert_allclose(Q[~has], base)
    np.testing.assert_allclose(Q[has], base + 40e3*0.02*(30e3 - 10e3)/1e4)   # held above the cap


def test_every_flow_term_conserves_charge():
    m = ChargeResponse(curve=(0.1, 0.05), flows=every_term())
    X = ramp(trace(peak=48e3))[0]
    st = m.prepare(X)
    M = m.charge_moved(X, st)
    assert np.abs(M).max() > 1                                     # something moves
    np.testing.assert_allclose(M.sum((-1, -2)), 0, atol=1e-6*np.abs(M).sum())


def test_each_term_alone_conserves_charge():
    X = ramp(trace(peak=48e3))[0]
    for name in TERMS:
        m = ChargeResponse(curve=(), flows={name: 1.0})
        M = m.charge_moved(X, m.prepare(X))
        np.testing.assert_allclose(M.sum((-1, -2)), 0, atol=1e-9*max(np.abs(M).sum(), 1), err_msg=name)


def test_profile_fixed_per_exposure_matches_a_refit_for_steady_light():
    m = ChargeResponse(curve=(), flows={'edge_rows_m1': 0.05, 'edge_rows_m2': 0.1})
    X = ramp(trace(peak=40e3))[0]
    st = m.prepare(X)
    np.testing.assert_allclose(m.charge_moved(X, st), m.charge_moved(X, st, refit_profile=True), atol=1e-6)


def test_profile_axis_columns_is_the_transpose():
    flows = every_term(3)
    X = ramp(trace(peak=45e3))[0]
    mr = ChargeResponse(curve=(0.1,), flows=flows)
    mc = ChargeResponse(curve=(0.1,), flows=flows, profile_axis='cols')
    Xt = np.swapaxes(X, -1, -2)
    a = mr.correct(X, mr.prepare(X))
    b = mc.correct(Xt, mc.prepare(Xt))
    np.testing.assert_allclose(np.swapaxes(b, -1, -2), a, rtol=1e-9, atol=1e-6)


def test_valid_differences_stop_within_reach_of_the_ceiling_or_a_full_pixel():
    X = ramp(trace(peak=20e3))[0]
    X[3:, 9, 8] = 52e3                                             # passes the ceiling at read 3
    ok = valid_differences(X, ceiling=5e4, reach=2, reach_cols=1)
    assert ok[:2, 9, 8].all() and not ok[2:, 9, 8].any()
    assert not ok[2:, 7:12, 7:10].any() and ok[:2, 7:12, 7:10].all()
    assert ok[:, 9, 11].all() and ok[:, 4, 8].all()                 # out of reach
    Y = np.cumsum(np.full((NG, 3, 3), 10e3), axis=0)
    Y[3:, 1, 1] = Y[2, 1, 1] + 100                                  # stops rising above 25 kDN: full
    assert full_pixels(Y)[2:, 1, 1].all() and not full_pixels(Y)[:2, 1, 1].any()


def test_light_is_the_mean_valid_group_difference():
    X = ramp(trace())[0]
    ok = np.ones((NG - 1, NR, NC), bool)
    ok[2:, 0, 0] = False
    np.testing.assert_allclose(pixel_light(X, ok), trace(), atol=1e-9)


def test_reference_file_round_trip(tmp_path):
    rng = np.random.default_rng(4)
    m = ChargeResponse(curve=(0.12, -0.3, 0.2), flows=every_term(5), pixel_knots=(0., 2e4, 3e4),
                       pixel_coeffs=rng.normal(size=(6, 7, 3)).astype(np.float32),
                       pixel_cap=np.where(rng.random((6, 7)) > 0.5, 4e4, np.inf), pixel_origin=(10, 20),
                       ceiling=4.5e4, reach=4, profile_axis='cols', metadata=dict(instrument='TEST', n=3))
    m.save(tmp_path/'ref.fits')
    r = ChargeResponse.load(tmp_path/'ref.fits')
    assert r.flows == m.flows and r.metadata == m.metadata and r.profile_axis == 'cols'
    assert r.pixel_origin == (10, 20) and r.reach == 4 and r.ceiling == 4.5e4
    np.testing.assert_allclose(r.curve, m.curve)
    np.testing.assert_allclose(r.pixel_coeffs, m.pixel_coeffs)
    np.testing.assert_array_equal(r.pixel_cap, m.pixel_cap)


def test_unknown_terms_are_refused():
    with pytest.raises(ValueError, match='unknown flow terms'):
        ChargeResponse(curve=(), flows={'magic': 1.0})


def test_spill_guard_marks_only_the_neighbours():
    m = ChargeResponse(curve=(), flows={})
    fl = np.zeros((NG - 1, NR, NC), bool)
    fl[2:, 9, 8] = True
    g = m.spill_guard(fl, rows=2, cols=1)
    assert not g[:2].any() and not g[:, 9, 8].any()
    assert g[2:, 7:12, 7:10].sum() == 2*(5*3 - 1)
    assert g.sum() == 2*(5*3 - 1)


def test_calibration_limit_from_clamps():
    raw = np.cumsum(np.full((NG, 3, 4), 15e3), axis=0) + 10e3
    raw[3:, 0, 0] = raw[2, 0, 0] + 50                              # fills at 40 kDN raw
    raw[3:, 1, 1] = raw[2, 1, 1] + 20
    c = exposure_clamps(raw)
    assert np.isnan(c).sum() == c.size - 2
    clamps = measure_clamps([c, c + 100])
    lim, info = calibration_limit(clamps, margin=2e3)
    assert lim[0, 0] == pytest.approx(clamps[0, 0] - 2e3)
    assert info['measured'] == 2
    assert lim[2, 3] == pytest.approx(info['default'])
    assert info['default'] < np.nanmin(clamps) - 2e3


def test_clamp_factor_and_predicted_limit():
    rng = np.random.default_rng(3)
    clamps = np.full((20, 30), np.nan)
    clamps[5:15, 5:25] = 62e3 + rng.normal(0, 700, (10, 20))
    ref = 0.96*np.where(np.isfinite(clamps), clamps, 62e3) + rng.normal(0, 100, clamps.shape)
    tail = np.zeros(clamps.shape, bool)
    tail[5:15, 5:9] = True                                         # a fifth of the measured pixels sit far lower
    ref[tail] -= rng.uniform(3e3, 14e3, tail.sum())
    f, info = clamp_factor(ref, clamps)
    assert f == pytest.approx(0.96, abs=5e-4)
    assert info['n_measured'] == 200 and not info['used'][tail].any() and info['n_used'] >= 155
    assert info['scatter'] == pytest.approx(100, rel=0.25)
    ref[0, 0] = np.nan                                             # no reference value: falls back to the default
    lim, li = calibration_limit(clamps, margin=2e3, predicted=ref/f)
    assert lim[10, 10] == pytest.approx(clamps[10, 10] - 2e3)       # measured clamps win
    assert lim[1, 1] == pytest.approx(ref[1, 1]/f - 2e3)
    assert lim[0, 0] == pytest.approx(li['default'])
    assert li['predicted'] == clamps.size - 200 - 1


# ------------------------------------------------------------------------------------------------------ JWST layer

def bare_dataset():
    dataset = object.__new__(jwst.load)
    dataset.status = {step: None for step in ('jump', 'clean_flicker_noise', 'group_1f', 'dq_init', 'saturation',
                                              'superbias', 'refpix', 'linearity', 'dark_sub', 'ramp_fit',
                                              'tracing')}
    dataset.calibration_parameters = {}
    dataset.mode_definition = instruments.get_mode('nirspec/prism')
    dataset.ramp_fit_method, dataset.ramp_fit_options = 'jwst', {}
    dataset.outputfolder = 'unused/'
    return dataset


def test_detector_calibration_options_of_the_charge_response(tmp_path):
    m = ChargeResponse(curve=(0.1,), flows={})
    m.save(tmp_path/'ref.fits')
    dataset = bare_dataset()

    def calibrate(**options):
        with pytest.raises(AttributeError, match='ramps_per_segment'):
            dataset.detector_calibration(save=False, **options)

    calibrate(charge_response=str(tmp_path/'ref.fits'))
    assert dataset.actual_suffix == 'chresp_' and dataset.charge_response.curve == (0.1,)
    calibrate(charge_response=m, suffix='run', calibration_limit='limit.fits')
    assert dataset.actual_suffix == 'run_chresp_'
    assert dataset.calibration_parameters['saturation'] == {'override_saturation': 'limit.fits', 'n_pix_grow_sat': 0}
    calibrate(calibration_limit='limit.fits', parameters={'saturation': {'n_pix_grow_sat': 1}})
    assert dataset.calibration_parameters['saturation']['n_pix_grow_sat'] == 1
    with pytest.raises(ValueError, match='choose one'):
        dataset.detector_calibration(charge_response=m, self_linearity=True)
    with pytest.raises(ValueError, match='needs charge_response'):
        dataset.detector_calibration(parameters={'charge_response': {'spill_rows': 1}})
    with pytest.raises(ValueError, match='Unknown'):
        dataset.detector_calibration(charge_response=m, parameters={'charge_response': {'rows': 1}})


def test_the_step_corrects_ramps_and_sets_exposure_flags():
    models = pytest.importorskip('stdatamodels.jwst.datamodels')
    from stdatamodels.jwst.datamodels import dqflags
    from transitspectroscopy.jwst_references import charge_response_step, prepare_charge_response
    sat, dnu, floor = (dqflags.pixel[n] for n in ('SATURATED', 'DO_NOT_USE', 'AD_FLOOR'))
    data = ramp(trace(peak=45e3), nint=9, noise=5.0).astype(np.float32)
    gdq = np.zeros(data.shape, np.uint8)
    gdq[:6, 4:, 9, 8] = sat                                         # past the limit in most integrations
    gdq[0, 3:, 9, 12] = sat                                         # in one only
    gdq[:6, :, 9, 5] = sat                                         # from the first read on
    gdq[2, 1, 3, 10] = floor | dnu                                  # another step's flag
    gdq[2, 4, 9, 8] |= dnu
    r = models.RampModel(data=data.copy(), groupdq=gdq, pixeldq=np.zeros((NR, NC), np.uint32))
    r.meta.subarray.xstart, r.meta.subarray.ystart = 1, 1
    m = ChargeResponse(curve=(0.1,), flows={'couple_rows_m1': 0.02, 'edge_rows_m1': 0.05})
    m, st = prepare_charge_response([r], m)
    expect = np.stack([m.correct(d.astype(float), st) for d in data])
    out = charge_response_step(r, m, st, spill_rows=1, spill_cols=0)
    np.testing.assert_allclose(out.data, expect, rtol=1e-6)
    g = out.groupdq
    assert ((g[:, 4:, 9, 8] & sat) != 0).all() and not (g[:, :4, 9, 8] & sat).any()
    assert not (g[:, :, 9, 12] & (sat | dnu)).any()                # a single integration's flag is not kept
    assert ((g[:, 4:, [8, 10], 8] & dnu) != 0).all() and not (g[:, 4:, [8, 10], 8] & sat).any()
    assert not (g[:, :, 9, [7, 9]] & dnu).any()
    # like the JWST saturation step: SATURATED alone, and the other flags of a read stay
    assert (g[:, 4:, 9, 8] & dnu != 0).sum() == 1 and g[2, 4, 9, 8] == sat | dnu
    assert g[2, 1, 3, 10] == floor | dnu
    # a pixel past its limit at the first read: that read is flagged too, and its neighbours' from it on
    assert ((g[:, :, 9, 5] & sat) != 0).all() and (g[:, :, 9, 5] & dnu == 0).all()
    assert ((g[:, :, [8, 10], 5] & dnu) != 0).all()
    assert any('charge-response' in str(h) for h in out.history)


def test_first_read_past_the_limit_is_flagged():
    X = ramp(trace(peak=45e3))[0]
    m = ChargeResponse(curve=(0.1,), flows={})
    lim = np.full((NR, NC), np.inf)
    lim[9, 5] = X[0, 9, 5] - 1.0                                    # at its limit in the first read
    lim[9, 6] = X[2, 9, 6] - 1.0                                    # from the third read on
    st = m.prepare(X, limit=lim)
    reads = st.flagged_reads()
    assert reads[:, 9, 5].all() and st.flagged[:, 9, 5].all()
    assert not reads[:2, 9, 6].any() and reads[2:, 9, 6].all()


def test_exposure_summaries_combine():
    """summaries of the parts of an exposure join into the whole exposure's: counts add, and the median ramp is the
    median of the parts' medians weighted by their integrations"""
    from transitspectroscopy.jwst_references import combine_exposure_summaries
    rng = np.random.default_rng(3)
    parts = [dict(median_ramp=rng.normal(size=(4, 3, 5)).astype(np.float32),
                  saturated=rng.integers(0, 10, (4, 3, 5)), integrations=n) for n in (10, 30, 10)]
    whole = combine_exposure_summaries(parts)
    assert whole['integrations'] == 50
    assert np.array_equal(whole['saturated'], sum(p['saturated'] for p in parts))
    assert np.allclose(whole['median_ramp'], parts[1]['median_ramp'])   # the part holding most integrations
    assert np.allclose(combine_exposure_summaries([parts[0]])['median_ramp'], parts[0]['median_ramp'])


def ramp_model(data, gdq=None):
    models = pytest.importorskip('stdatamodels.jwst.datamodels')
    r = models.RampModel(data=data.copy(), groupdq=np.zeros(data.shape, np.uint8) if gdq is None else gdq,
                         pixeldq=np.zeros(data.shape[-2:], np.uint32))
    r.meta.subarray.xstart, r.meta.subarray.ystart = 1, 1
    r.meta.exposure.nints, r.meta.exposure.ngroups = data.shape[:2]
    r.meta.exposure.nframes = 1
    r.meta.filename = 'test_nrs1.fits'
    return r


def test_coverage_of_the_pixel_terms():
    coeffs, cap = np.zeros((NR, NC, 1)), np.full((NR, NC), np.inf)
    coeffs[5:, :, 0] = 1e-3
    cap[8:] = 10e3
    m = ChargeResponse(curve=(0.1,), flows={}, pixel_knots=(0.,), pixel_coeffs=coeffs, pixel_cap=cap)
    c = m.coverage(np.full((NR, NC), 11e3))                       # 1 kDN above: within the margin
    assert (c['code'][:5] == 2).all() and (c['code'][5:] == 0).all()
    c = m.coverage(np.full((NR, NC), 20e3))
    assert (c['code'][5:8] == 0).all() and (c['code'][8:] == 1).all()
    assert (ChargeResponse(curve=(0.1,), flows={}).coverage(np.ones((NR, NC)))['code'] == 2).all()


def test_one_group_and_zero_frame(caplog):
    from transitspectroscopy.jwst_references import charge_response_step, prepare_charge_response
    full = ramp(trace(peak=45e3), nint=3, noise=5.0).astype(np.float32)
    m = ChargeResponse(curve=(0.1,), flows={'couple_rows_m1': 0.02, 'edge_rows_m1': 0.05})
    r = ramp_model(full[:, 2:3])
    m, st = prepare_charge_response([r], m)
    out = charge_response_step(r, m, st)
    np.testing.assert_allclose(out.data, m.linearize(full[:, 2:3]), rtol=1e-6)
    assert 'one group per integration' in caplog.text
    r = ramp_model(full)
    zf = full[:, 1].copy()
    zf[:, 4, 4] = 0
    r.meta.exposure.zero_frame, r.meta.exposure.nframes = True, 4
    r.zeroframe = zf
    m, st = prepare_charge_response([r], m)
    out = charge_response_step(r, m, st)
    np.testing.assert_allclose(out.zeroframe, np.where(zf == 0, 0, m.linearize(zf)), rtol=1e-6)
    assert (out.zeroframe[:, 4, 4] == 0).all() and 'average 4 frames' in caplog.text


def test_charge_decoupling_step(tmp_path, caplog):
    pytest.importorskip('jwst')
    from transitspectroscopy.charge_decoupling import ChargeDecouplingStep
    from transitspectroscopy.jwst_references import (charge_response_step, combine_exposure_summaries,
                                                     prepare_charge_response)
    m = ChargeResponse(curve=(0.1,), flows={'couple_rows_m1': 0.02, 'edge_rows_m1': 0.05},
                       metadata={'detector': 'NRS1'})
    f = str(tmp_path/'response.fits')
    m.save(f)
    data = ramp(trace(peak=45e3), nint=8, noise=5.0).astype(np.float32)
    whole = ramp_model(data)
    m, st = prepare_charge_response([whole], f)
    expect = charge_response_step(ramp_model(data), m, st).data

    def step(r, **options):
        s = ChargeDecouplingStep(response_file=f, output_dir=str(tmp_path), **options)
        return s.process(r)

    out = step(whole, save_coverage=True)
    np.testing.assert_allclose(out.data, expect)
    np.testing.assert_array_equal(whole.data, data)                # the input is not changed
    assert out.meta.cal_step.linearity == 'COMPLETE'
    assert (np.load(tmp_path/'test_nrs1_chargedecoupling_coverage.npz')['code'] == 2).all()
    # two segments: summaries first, then each with the exposure's
    parts = [ramp_model(data[:4]), ramp_model(data[4:])]
    for i, r in enumerate(parts):
        r.meta.exposure.nints, r.meta.exposure.segment_number = 8, i + 1
        r.meta.filename = f'seg{i}.fits'
        kept = step(r, save_state=True, stop_after_state=True)
        np.testing.assert_array_equal(kept.data, r.data)
    joined = str(tmp_path/'all.npz')
    combine_exposure_summaries([str(tmp_path/f'seg{i}_chargedecoupling_state.npz') for i in (0, 1)], joined)
    a, b = (step(r, user_state=joined) for r in parts)
    assert 'segment of a longer exposure' not in caplog.text
    np.testing.assert_allclose(np.concatenate([a.data, b.data]), expect, rtol=1e-3)
    step(parts[1])
    assert 'segment of a longer exposure' in caplog.text
    # no file: skipped, unchanged
    out = ChargeDecouplingStep().process(ramp_model(data))
    assert out.meta.cal_step.linearity == 'SKIPPED'
    np.testing.assert_array_equal(out.data, data)


def test_a_pixel_whose_level_is_not_its_charge_is_flagged(caplog):
    """a lit pixel that starts every integration high gets DO_NOT_USE, and its level stays out of the flows"""
    pytest.importorskip('jwst')
    from stdatamodels.jwst.datamodels import dqflags
    from transitspectroscopy.jwst_references import charge_response_step, prepare_charge_response
    light = trace(peak=30e3)
    data = (ramp(light, nint=5, noise=5.0) + light - 100).astype(np.float32)   # the first read holds one group's light
    m = ChargeResponse(curve=(0.05,), flows={'couple_cols_m1': 0.02})
    r = ramp_model(data)
    m, st = prepare_charge_response([r], m)
    assert not st.offset.any() and not np.asarray(charge_response_step(r, m, st).pixeldq).any()
    good = r.data.copy()
    high = data.copy()
    high[:, :, 10, 8] += 15e3
    high[:, :, 1, 9] += 15e3                                        # hardly any light: not looked at
    r = ramp_model(high)
    m, st = prepare_charge_response([r], m)
    assert [tuple(map(int, p)) for p in zip(*np.where(st.offset))] == [(10, 8)] and st.bad[10, 8]
    out = charge_response_step(r, m, st)
    dq = np.asarray(out.pixeldq)
    assert dq[10, 8] == dqflags.pixel['DO_NOT_USE'] and (dq != 0).sum() == 1
    assert 'not their charge' in caplog.text
    assert np.abs(out.data[:, :, 10, 7]/good[:, :, 10, 7] - 1).max() < 0.01
