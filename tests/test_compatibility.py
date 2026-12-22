"""Public contracts and runtime regressions; scientific legacy quirks are explicit."""
import ast
import inspect
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import transitspectroscopy as ts
from transitspectroscopy import jwst, spectroscopy, transitfitting, utils
from simulated_spectra import simulate


def test_legacy_signatures_and_top_level_exports():
    # Signatures are checked on the imported objects, so functions may move (for
    # example into transitspectroscopy.core) as long as the public contract holds.
    snapshot = json.loads((Path(__file__).parent / 'legacy_api.json').read_text())
    for name, previous in snapshot.items():
        module, *path = name.split('.')
        obj = getattr(ts, module)
        for part in path:
            obj = getattr(obj, part)
        parameters = [p for p in inspect.signature(obj).parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if len(path) == 2:  # methods: inspect.signature on the class attribute keeps self
            assert parameters[0].name == 'self', name
        names = [p.name for p in parameters]
        assert names[:len(previous['args'])] == previous['args'], name
        defaults = {p.name: p.default for p in parameters if p.default is not p.empty}
        old_defaults = dict(zip(previous['args'][-len(previous['defaults']):], previous['defaults']))
        for argument, value in old_defaults.items():
            assert ast.literal_eval(value) == defaults[argument], (name, argument)
        if previous['kwarg']:
            kwarg = [p.name for p in inspect.signature(obj).parameters.values() if p.kind == p.VAR_KEYWORD]
            assert kwarg == [previous['kwarg']], name
        if len(path) == 1:
            assert hasattr(getattr(ts, module), path[0])
            if module != 'timeseries':
                assert hasattr(ts, path[0]), name
    assert list(inspect.signature(transitfitting.fit_data).parameters)[:2] == ['data_dictionary', 'priors']
    assert ts.load is jwst.load


def test_core_import_with_optional_packages_blocked():
    code = '''
import sys, importlib.abc, importlib.util
blocked = {'jwst','gwcs','juliet','ray','astroquery','pandas','Marsh','CCF'}
find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *args: None if name.split('.')[0] in blocked else find_spec(name, *args)
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'jwst','gwcs','juliet','ray','astroquery','pandas','Marsh','CCF'}:
            raise ModuleNotFoundError('deliberately unavailable: '+fullname)
sys.meta_path.insert(0, Block())
import _support
import transitspectroscopy as ts
import numpy as np
lags, ccf = ts.get_ccf(np.arange(8.), np.ones(8), lag_step=1.)
assert len(lags) == len(ccf) == 7
assert ts.getFastSimpleSpectrum(np.ones((20,8)),np.full(8,10.),3).shape == (8,)
try:
    ts.transitfitting.notremote_fit_data({'times':[], 'flux':[], 'error':[]},{})
except ImportError as exc:
    assert 'juliet' in str(exc)
else:
    raise AssertionError('missing capability did not raise')
assert not any(x in sys.modules for x in ['jwst','juliet','ray','pandas','astroquery'])
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).parent,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('starting_point', [None, {'p_p1': .1}])
@pytest.mark.parametrize('regressors', [(), ('GP_external_parameters',),
    ('linear_external_parameters',), ('GP_external_parameters','linear_external_parameters')])
def test_serial_parallel_fits_return_results(monkeypatch, regressors, starting_point):
    calls = []
    def load(**kwargs):
        calls.append(kwargs)
        return NS(fit=lambda **options: {'folder':kwargs['out_folder'], 'sampler':options['sampler']})
    monkeypatch.setattr(transitfitting, 'juliet', NS(load=load))
    fake_ray = NS(init=lambda **kw: None, get=lambda values: values,
                  remote=lambda fn: NS(remote=fn))
    monkeypatch.setattr(transitfitting, 'ray', fake_ray)
    monkeypatch.setitem(sys.modules, 'ray', fake_ray)
    monkeypatch.setattr(transitfitting.fit_data, '_remote', None)
    data = {'times':np.arange(5.), 'flux':np.ones(5), 'error':np.full(5,.1)}
    data.update({name: np.arange(5.) for name in regressors})
    options = {} if starting_point is None else {
        'starting_points': {'a': starting_point, 'b': starting_point}}
    serial = transitfitting.fit_lightcurves({'a':data,'b':data}, {'a':{},'b':{}}, sampler='test', **options)
    parallel = transitfitting.fit_lightcurves({'a':data,'b':data}, {'a':{},'b':{}}, sampler='test', nthreads=2, **options)
    assert serial == parallel == {'a':{'folder':'a','sampler':'test'}, 'b':{'folder':'b','sampler':'test'}}
    for call in calls:
        assert call['starting_point'] == starting_point
        assert set(call['t_lc']) == {'SOSS'}
        assert ('GP_regressors_lc' in call) == ('GP_external_parameters' in regressors)
        assert ('linear_regressors_lc' in call) == ('linear_external_parameters' in regressors)


def test_trace_default_end_and_bad_first_column():
    rows = np.arange(32.)
    frame = np.tile(np.exp(-(rows-16.)**2/8.)[:,None], (1,8))
    dq = np.zeros_like(frame, dtype=int)
    explicit = spectroscopy.trace_spectrum(frame, dq, 7, 16., xend=0, method='centroid')
    default = spectroscopy.trace_spectrum(frame, dq, 7, 16., method='centroid')
    np.testing.assert_array_equal(default, explicit)
    dq[:,7] = 1
    x, y = spectroscopy.trace_spectrum(frame, dq, 7, 16., method='centroid')
    assert y[-1] == 16. and np.all(np.isfinite(y))


def test_pm_ccf_and_spline_error():
    x = np.arange(30.)
    y = np.exp(-(x-15.)**2/5.)
    shifts, score = spectroscopy.get_pm_ccf(x, y, x, y)
    assert abs(shifts[np.argmin(score)]) < 1e-12
    with pytest.raises(ValueError, match='nknots'):
        utils.fit_spline(x, y)


def test_mask_without_dq_and_nan_helper():
    frame = simulate()['data']
    a = jwst.get_uniluminated_mask(frame)
    b = jwst.get_uniluminated_mask(frame, pixeldq=np.zeros_like(frame))
    np.testing.assert_array_equal(a, b)
    dataset = jwst.load.__new__(jwst.load)
    dataset.calibration_parameters = {'tracing':{'row_window':3,'column_window':3}}
    frame = np.ones((7,7))
    frame[3,3] = np.nan
    result = dataset.interpolate_nans(frame, np.where(np.isnan(frame)))
    assert result[3,3] == 1. and np.isnan(frame[3,3])


def test_initialize_suffix_none(tmp_path):
    dataset = jwst.load.__new__(jwst.load)
    dataset.outputfolder = str(tmp_path)+'/'
    dataset.calibration_parameters = {'ramp_fit':{'suffix':'old'}}
    dataset.initialize_step('ramp_fit', {}, True, None, None)
    assert dataset.suffix == '' and dataset.actual_suffix == ''
    assert dataset.calibration_parameters['ramp_fit']['suffix'] == 'ramp_fitstep'


def test_segment_arrays_remain_linked():
    dataset = jwst.load.__new__(jwst.load)
    dataset.nints, dataset.ngroups, dataset.nrows, dataset.ncols = 3, 2, 2, 2
    dataset.ints_per_segment = [1, 2]
    dataset.ramps_per_segment = [NS(data=np.ones((n,2,2,2)), err=np.ones((n,2,2,2)),
        groupdq=np.zeros((n,2,2,2),dtype=np.uint32), pixeldq=np.zeros((2,2),dtype=np.uint32)) for n in (1,2)]
    dataset.merge_ramps_segments()
    dataset.ramps[1,0,0,0] = 42.
    assert dataset.ramps_per_segment[1].data[0,0,0,0] == 42.
    dataset.ramps_per_segment[0].groupdq[0,0,0,0] = 4
    assert dataset.groupdq[0,0,0,0] == 4


def test_legacy_jump_dq_and_input_ownership(monkeypatch):
    # This records existing overwrite behavior; changing DQ policy is separate.
    segment = NS(data=np.zeros((3,2,1,1)), groupdq=np.full((3,2,1,1),2,dtype=np.uint32))
    from transitspectroscopy.core import detector
    monkeypatch.setattr(detector, 'outlier_detector', lambda *args, **kw: np.array([1]))
    output = jwst.tso_jumpstep([segment], window=3)
    assert output[0].groupdq[1,1,0,0] == 4
    assert segment.groupdq[1,1,0,0] == 2
    assert np.shares_memory(output[0].data, segment.data)


def test_legacy_cds_timestamp_units():
    segment = NS(data=np.arange(6.).reshape(2,3,1,1), shape=(2,3,1,1),
        meta=NS(exposure=NS(ngroups=3,frame_time=1.,group_time=2.),
                observation=NS(date='2020-01-01',time='00:00:00')))
    times, frames = jwst.get_cds(segment)
    np.testing.assert_array_equal(frames, np.ones((4,1,1)))
    # Known legacy seconds-as-days bug is frozen rather than silently corrected.
    np.testing.assert_allclose(np.diff(times), [2.,5.,2.])


def test_simple_background_mutation_is_preserved():
    frame = np.full((32,5),10.)
    spectroscopy.getSimpleSpectrum(frame, np.arange(5), np.full(5,16.),3,
                                    background_radius=10,correct_bkg=True)
    assert not np.all(frame == 10.)


@pytest.mark.parametrize('product,expected', [('ramp','RAMP'), ('ramps','RAMP'), ('uncal','UNCAL')])
def test_mast_product_aliases(monkeypatch, product, expected):
    from astropy.table import Table
    products = Table({'obs_id':['jw12345005']*2, 'description':['detector']*2,
        'productSubGroupDescription':['RAMP','UNCAL'], 'productType':['AUXILIARY','SCIENCE'],
        'size':[1024,2048]})
    selected = []
    class DownloadReached(Exception):
        pass
    def download(rows, **kwargs):
        selected.extend(rows['productSubGroupDescription'])
        raise DownloadReached  # Check selection without network/filesystem side effects.
    monkeypatch.setattr(jwst, 'Observations', NS(query_criteria=lambda **kw:None,
        get_product_list=lambda _:products, download_products=download))
    with pytest.raises(DownloadReached):
        jwst.download(12345,5,data_product=product)
    assert selected == [expected]


def test_download_selects_exposure_segments_detectors(monkeypatch, tmp_path):
    from astropy.table import Table
    names = ['jw01118005001_04101_00001-seg001_nrs1_uncal.fits', 'jw01118005001_04101_00001-seg002_nrs1_uncal.fits',
             'jw01118005001_04101_00001-seg001_nrs2_uncal.fits', 'jw01118005001_04102_00001-seg001_nrs1_uncal.fits']
    products = Table({'obs_id':['jw01118005']*4, 'description':['detector']*4,
        'productSubGroupDescription':['UNCAL']*4, 'productType':['SCIENCE']*4, 'size':[1]*4,
        'productFilename':names})
    selected = []
    def download(rows, **kwargs):
        selected.extend(rows['productFilename'])
        raise RuntimeError('stop')
    monkeypatch.setattr(jwst, 'Observations', NS(query_criteria=lambda **kw:None,
        get_product_list=lambda _:products, download_products=download))
    with pytest.raises(RuntimeError):
        jwst.download(1118, 5, outputfolder=str(tmp_path), exposure='jw01118005001_04101_00001',
                      segments=[1], detectors=['NRS1'])
    assert selected == [names[0]]
    (tmp_path/names[0]).write_text('already here')
    assert jwst.download(1118, 5, outputfolder=str(tmp_path), exposure='jw01118005001_04101_00001',
                         segments=[1], detectors=['nrs1']) == [str(tmp_path)+'/'+names[0]]


@pytest.mark.parametrize('instrument,grating,mode', [('MIRI',None,'miri/photometry'),
                                                    ('NIRSPEC','PRISM','nirspec/prism')])
def test_missing_filter_mode_status(instrument,grating,mode):
    steps = NS(**{name:'COMPLETE' for name in ['dq_init','saturation','refpix','linearity',
        'dark_sub','jump','ramp_fit','superbias','reset','emicorr']})
    data = NS(meta=NS(cal_step=steps,instrument=NS(name=instrument,filter=None,
                                                grating=grating,pupil=None)))
    dataset = jwst.load.__new__(jwst.load)
    dataset.check_status(data)
    assert dataset.filter == 'none' and dataset.mode == mode


@pytest.mark.parametrize('zero_nans,profile_method,parallel', [(True,None,False), (False,None,False),
    (True,'polynomial',False), (True,'gp',False), (True,'gp',True)])
def test_stage2_schema_filenames_and_cache(tmp_path, monkeypatch, zero_nans, profile_method, parallel):
    v = simulate(ncolumns=512)
    cube = np.stack([v['data'],v['data']*1.01,v['data']*.99])
    error = np.sqrt(np.broadcast_to(v['variance'],cube.shape)).copy()
    cube[0,16,100] = np.nan
    error[0,16,100] = np.nan
    meta = NS(instrument=NS(name='NIRSPEC', filter='CLEAR', grating='PRISM', detector='NRS1',fixed_slit='S1600A1'),
              subarray=NS(name='SUB512'))
    rate = NS(data=cube, err=error, dq=np.zeros_like(cube), meta=meta)
    inputs = {'rampstep':[rate], 'ints_per_segment':[3], 'times':2450000.+np.arange(3)/86400.}
    class WCS:
        def __call__(self, x, y):
            return x*0., y*0., 1.+x/100.
    monkeypatch.setattr(jwst, 'calwebb_spec2', NS(assign_wcs_step=NS(AssignWcsStep=NS(call=lambda x:x))))
    monkeypatch.setattr(jwst, 'assign_wcs', NS(nrs_wcs_set_input=lambda *args:WCS()))
    monkeypatch.setattr(jwst, 'wcstools', NS(grid_from_bounding_box=lambda bounds:np.meshgrid(np.arange(512),np.arange(32))))
    # Trace finding is tested separately; retain spline smoothing and extraction.
    def trace(image, flags, xstart, ystart, xend, **kwargs):
        x = np.arange(min(xstart,xend),max(xstart,xend)+1)
        return x, v['centers'][x]
    monkeypatch.setattr(jwst, 'trace_spectrum', trace)
    options = {} if profile_method is None else dict(optimal_extraction=True,
        extraction_backend='python', profile_method=profile_method,
        extraction_options={'polynomial_spacing':1.})
    if parallel:
        monkeypatch.setattr(jwst, 'ray', NS(init=lambda **k:None, is_initialized=lambda:True,
            shutdown=lambda:None, remote=lambda fn:NS(remote=fn), get=lambda values:values))
        options['nthreads'] = 2
    result = jwst.stage2(inputs, zero_nans=zero_nans,scale_1f=False,
                        outputfolder=str(tmp_path),suffix='test',aperture_radius=7, **options)
    assert set(result) == {'metadata','tso','tso_err','traces','spectra','whitelight','whitelight_err','products'}
    assert set(result['products']) == {'nrs1_corrected','nrs1_original','nrs1_whitelight'}
    np.testing.assert_array_equal(result['products']['nrs1_corrected'].flux, result['spectra']['corrected'])
    assert set(result['traces']) == {'times','x','y','ycorrected','ysmoothed'}
    keys = {'times','original','original_err','corrected','corrected_err','wavelength_map','wavelengths'}
    if profile_method is not None:
        keys |= {'P','Ps','extraction_settings'} | ({'weight_variance','background'} if profile_method == 'polynomial' else set())
    assert set(result['spectra']) == keys
    assert result['spectra']['original'].shape == (3,441)
    assert np.all(np.isfinite(result['tso_err']))
    assert np.isnan(rate.data[0,16,100])
    folder = tmp_path/'pipeline_outputs'
    assert (folder/'traces_test.pkl').exists()
    spectra_path = folder/'spectra_test.pkl' if profile_method is None else next(folder.glob('spectra_optimal_test_*.pkl'))
    with spectra_path.open('rb') as handle:
        cached = pickle.load(handle)
    monkeypatch.setattr(jwst, 'trace_spectrum', lambda *a,**k:pytest.fail('cache should skip tracing'))
    again = jwst.stage2(inputs, zero_nans=zero_nans,scale_1f=False,
                       outputfolder=str(tmp_path),suffix='test',aperture_radius=7, **options)
    np.testing.assert_array_equal(again['spectra']['original'],cached['original'])
    if profile_method == 'gp' and not parallel:
        changed = dict(options, gp_options={'length_scale':40.})
        jwst.stage2(inputs, zero_nans=zero_nans,scale_1f=False,
                    outputfolder=str(tmp_path),suffix='test',aperture_radius=7, **changed)
        assert len(list(folder.glob('spectra_optimal_test_gp_*.pkl'))) == 2


def test_stage2_optimal_with_flagged_core_pixels(tmp_path, monkeypatch):
    """Flagged core pixels of a bright PRISM-like spectrum, at the mode's own spacing (0.1 pixels): the trace and the
    optimal spectrum of stage2 are those of the unflagged frames."""
    from scipy.special import ndtr
    rng = np.random.default_rng(3)
    x = np.arange(512)
    centers, width = 14.6 + 0.3*x/512, 0.6 + 0.5*x/512
    edges = np.arange(33)[:, None] - 0.5
    profile = np.diff(ndtr((edges - centers)/width), axis=0)
    flux = 1e5*np.exp(-((x - 150)/120.)**2) + 5e3
    model = profile*flux
    error = np.sqrt(model/20. + 4.)
    cube = model + rng.normal(size=(12,) + model.shape)*error
    dq = np.zeros(cube.shape, dtype=np.uint32)
    dq[:, 14, 100:130] = 1
    dq[:, 15, [200, 300]] = 1
    meta = NS(instrument=NS(name='NIRSPEC', filter='CLEAR', grating='PRISM', detector='NRS1', fixed_slit='S1600A1'),
              subarray=NS(name='SUB512'))
    class WCS:
        def __call__(self, x, y):
            return x*0., y*0., 1. + x/100.
    monkeypatch.setattr(jwst, 'calwebb_spec2', NS(assign_wcs_step=NS(AssignWcsStep=NS(call=lambda x: x))))
    monkeypatch.setattr(jwst, 'assign_wcs', NS(nrs_wcs_set_input=lambda *args: WCS()))
    monkeypatch.setattr(jwst, 'wcstools', NS(grid_from_bounding_box=lambda bounds: np.meshgrid(np.arange(512), np.arange(32))))
    def extract(name, flags, options):
        (tmp_path/name).mkdir(exist_ok=True)
        rate = NS(data=cube.copy(), err=np.broadcast_to(error, cube.shape).copy(), dq=flags, meta=meta)
        inputs = {'rampstep': [rate], 'ints_per_segment': [12], 'times': 2450000. + np.arange(12)/86400.}
        return jwst.stage2(inputs, mask_dq=True, scale_1f=False, outputfolder=str(tmp_path/name) + '/', suffix='t',
                           optimal_extraction=True, extraction_backend='python', extraction_options=options)
    results = {name: extract(name, flags, {'profile_integrations': 3})
               for name, flags in (('flagged', dq), ('clean', np.zeros_like(dq)))}
    assert results['flagged']['spectra']['Ps'].shape[0] == 3
    # PRISM fits a level per column by default; there is none here:
    level = results['flagged']['spectra']['background']
    assert level.shape == results['flagged']['spectra']['original'].shape and np.abs(np.median(level, axis=0)).max() < 1.0
    y = {k: np.median(r['traces']['ysmoothed'], axis=0) for k, r in results.items()}
    assert np.abs(y['flagged'] - y['clean']).max() < 0.1
    columns = results['flagged']['traces']['x'].astype(int)
    for r in results.values():
        spectrum = np.median(r['spectra']['original'], axis=0)
        np.testing.assert_allclose(spectrum, flux[columns], rtol=0.02)
    # The profile and weights of one run, given to another, are used as they are:
    fixed = extract('flagged', dq, {'profile': results['flagged']['spectra']['P'],
                                    'weights': results['flagged']['spectra']['weight_variance']})
    assert fixed['spectra']['Ps'].shape[0] == 0
    np.testing.assert_allclose(fixed['spectra']['original'], results['flagged']['spectra']['original'], rtol=1e-10)
    with pytest.raises(ValueError, match='profile must have shape'):
        extract('flagged', dq, {'profile': np.ones((32, 5))})
    assert 'background' not in extract('flagged', dq, {'profile_integrations': 3, 'fit_background': False})['spectra']
    assert 'weight_variance' not in extract('flagged', dq, {'profile_integrations': 3, 'weights': 'variance'})['spectra']
