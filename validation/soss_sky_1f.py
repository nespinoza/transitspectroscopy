"""Does a constant sky bias SOSS depths through the group 1/f step? The rate images of WASP-39 (ERS
1366) and HAT-P-14 (PID 1541) are split into the sky that Stage 2 fits (BackgroundStep) and the
starlight; ramps are built in which only the starlight transits (a grey depth) and every column
of every group has its own 1/f level; they go through the group 1/f step with the sky scaled like the star
(constant_sky False, before 2026-12-22) and kept constant; then the fitted sky is subtracted and
the box of 15 pixels each side summed, as Stage 2 does. Third case: the first, plus Stage 2's own level per
column (soss.extract_soss called directly, as for WASP-39 b in wasp39/; Stage 2 skips it for these rates).
CRDS_PATH=... CRDS_SERVER_URL=... python soss_sky_1f.py   ->  runs/soss_sky_1f/"""
import os
import sys
from types import SimpleNamespace as NS

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, '../tests')
import _support  # noqa: F401,E402
from jwst.background import BackgroundStep  # noqa: E402
from stdatamodels.jwst import datamodels  # noqa: E402
from transitspectroscopy import instruments, jwst, soss  # noqa: E402

OUT = 'runs/soss_sky_1f'
BKG = 'references/soss/jwst_niriss_bkg_0033.fits'
os.makedirs(OUT, exist_ok=True)
z = np.load('runs/onef-soss/seg001/onef_inputs.npz')  # traces (HAT-P-14; the others: < 2 rows away)
traces = {o: (z[f'order{o}_columns'].astype(int), z[f'order{o}_trace']) for o in (1, 2, 3)}
rows = np.arange(256)[:, None]
rng = np.random.default_rng(0)
nints, ngroups = 24, 4
dip = (np.arange(nints) >= 8) & (np.arange(nints) < 16)
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex='col')
for ax, (name, file, depth) in zip(axes.T, (('WASP-39 b', 'jw01366001001_04101_00001-seg001', .0213),
                                            ('HAT-P-14 b', 'jw01541001001_04101_00001-seg001', .0065))):
    model = datamodels.open(f'data/bots_background/{file}_nis_rate.fits')
    rate = np.array(model.data, float)
    done = BackgroundStep.call(model, override_bkg=BKG)
    sky = rate - np.array(done.data, float)
    sky = np.where(np.isfinite(sky), sky, 0.)
    print(name, 'background step', done.meta.cal_step.bkg_subtract, '| sky (DN/s) per 256 columns:',
          np.round([np.median(sky[5:250, i:i+256][sky[5:250, i:i+256] != 0]) for i in range(0, 2048, 256)], 2))
    star = np.where(np.isfinite(rate), rate, 0.) - sky
    times = 5.494*(np.arange(ngroups) + 1.)
    transit = 1 - depth*dip
    settings = jwst.group_1f_settings(instruments.get_mode('niriss/soss'))
    spectra = {}
    levels = rng.normal(0, 3, (nints, ngroups, 2048))
    for constant in (False, True):
        data = ((transit[:, None, None, None]*star + sky)*times[None, :, None, None]
                + levels[:, :, None, :]).astype(np.float32)
        ramp = NS(data=data, groupdq=np.zeros(data.shape, np.uint8), pixeldq=np.array(model.dq) & 1,
                  meta=NS(exposure=NS(integration_time=5.494*ngroups, group_time=5.494, frame_time=5.494,
                                      nframes=1)))
        rates = NS(data=(transit[:, None, None]*star + sky).astype(np.float32),
                   dq=np.zeros((nints, 256, 2048), np.uint32))
        jwst.group_difference_1f_from_traces([ramp], [rates], traces, star, sky,
                                             dict(settings, constant_sky=constant, scale_window_time=1.))
        slope = np.polynomial.polynomial.polyfit(times, np.moveaxis(ramp.data, 1, 0).reshape(ngroups, -1).astype(float),
                                                 1)[1].reshape(nints, 256, 2048) - sky
        spectra[constant] = {}
        if not constant:
            far = np.ones((256, 2048), bool)
            for c, t in traces.values():
                far[:, c] &= np.abs(rows - t) > 30
            valid = np.isfinite(rate) & ((np.array(model.dq) & 1) == 0)
            again = slope - np.array([soss.column_levels(f, valid, far, np.median(slope, 0), valid & ~far)
                                      for f in slope])[:, None, :]
            spectra['again'] = {}
            for o in (1, 2):
                c, t = traces[o]
                f = np.where(np.abs(rows - t) <= 15, again[:, :, c], 0).sum(1)
                spectra['again'][o] = 1e6*(1 - f[dip].mean(0)/f[~dip].mean(0) - depth)
            del again
        for o in (1, 2):
            c, t = traces[o]
            box = np.abs(rows - t) <= 15
            f = np.where(box, slope[:, :, c], 0).sum(1)
            d = 1 - f[dip].mean(0)/f[~dip].mean(0)
            ratio = np.where(box, sky[:, c], 0).sum(0)/np.where(box, star[:, c], 0).sum(0)
            spectra[constant][o] = 1e6*(d - depth), 1e6*depth*ratio
    del ramp, data, slope
    for o, bounds in ((1, range(0, 2048, 256)), (2, range(768, 1792, 256))):
        c = traces[o][0]
        for a in bounds:
            j = (c >= a) & (c < a + 256)
            if j.any():
                print(f'  order {o} columns {a:4d}+: depth error (ppm) before %+6.0f, now %+5.0f; expected before %+6.0f; before + Stage 2 levels %+5.0f' % (
                    np.nanmedian(spectra[False][o][0][j]), np.nanmedian(spectra[True][o][0][j]),
                    np.nanmedian(spectra[False][o][1][j]), np.nanmedian(spectra['again'][o][j])))
        k = c.size//64*64
        for constant, color, label in ((False, 'C1', 'sky scaled with the star (before)'), (True, 'C0', 'sky constant (now)')):
            ax[o-1].plot(c[:k].reshape(-1, 64).mean(1), np.nanmedian(spectra[constant][o][0][:k].reshape(-1, 64), 1),
                         'o-', ms=4, color=color, label=label)
        ax[o-1].plot(c[:k].reshape(-1, 64).mean(1), np.nanmedian(spectra[False][o][1][:k].reshape(-1, 64), 1), 'k--',
                     lw=1, label='depth x sky / starlight')
        ax[o-1].axhline(0, color='.6', lw=.7)
        ax[o-1].set_ylabel(f'order {o}: depth error (ppm)')
    ax[0].set_title(f'{name} (depth {1e6*depth:.0f} ppm)')
    ax[1].set_xlabel('detector column (red to blue)')
    ax[1].set_yscale('symlog', linthresh=100)
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(f'{OUT}/soss_sky_1f.png', dpi=110)
