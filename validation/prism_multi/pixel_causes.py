"""Why does the slope factor differ from 1? Each physical cause is put into the estimator before the sum, and
no factor is applied. If a cause is real, the factor's column pattern falls and the raw depths match SOSS
better. Causes: a per-pixel zero-level error measured from the lamp ramps, and per-pixel curves from the
fast lamp where they are measured. Also the factor predicted from the sharing law by automatic
differentiation (the Jacobian of the column light with respect to the star's brightness).
Run from validation/. Output: runs/prism_multi/pixel/causes.txt, zero_map.npy.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'brainstorm'))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402
from prism_reduce_ramps import references  # noqa: E402

OUT = Path('runs/prism_multi/pixel')
T = Path('runs/prism_multi/brainstorm')
SC = 6e4
e = np.load(T/'lamp_own_curve.npy')
L0 = lambda x: (x/SC + sum(c*(x/SC)**(n + 2) for n, c in enumerate(e)))*SC
lines = []


def log(s):
    lines.append(s)
    print(s, flush=True)


# 1. zero level per pixel from the 110-group lamps: line through the first groups, extended to the reset
zmaps = []
for ex in ('jw06647001001_01202_00001', 'jw09275001001_01202_00001', 'jw12554001001_01202_00001'):
    p = T/'lamp'/f'{ex}.fits'
    h = fits.getheader(p)
    bias = fits.getdata(references(h)['superbias'], 'SCI').astype(float)
    if bias.shape != (h['SUBSIZE2'], h['SUBSIZE1']):
        r0, c0 = h['SUBSTRT2'] - 1, h['SUBSTRT1'] - 1
        bias = bias[r0:r0 + h['SUBSIZE2'], c0:c0 + h['SUBSIZE1']]
    c = fits.getdata(p, 'SCI', do_not_scale_image_data=True).astype(float) + fits.getheader(p, 'SCI').get('BZERO', 0)
    m = np.median(c, axis=0) - bias
    del c
    m = m - np.median(m[:, np.r_[0:4, 28:32]], axis=1, keepdims=True)
    g = np.arange(1., 13.)
    y = L0(m[:12])            # groups 1-12, nearly linear
    A = np.c_[np.ones(12), g]
    co = np.linalg.lstsq(A, y.reshape(12, -1), rcond=None)[0]
    zmaps.append(co[0].reshape(m.shape[1:]))
Z = np.array(zmaps)
zero = np.mean(Z, axis=0)
np.save(OUT/'zero_map.npy', zero)
s = (np.arange(10, 21)[:, None], np.arange(85, 150)[None])
cs = Z[(slice(None),) + s].reshape(3, -1)
core = zero[s]
mad = 1.4826*np.median(np.abs(core - np.median(core)))
pair = (Z[0] - Z[2])[s].ravel()
log(f'robust: MAD {mad:.1f} DN; percentiles 1, 16, 84, 99: {np.percentile(core, [1, 16, 84, 99]).round(1)}; largest |z| {np.sort(np.abs(core.ravel()))[-6:].round(0)}')
log(f'epoch difference, MAD {1.4826*np.median(np.abs(pair - np.median(pair))):.1f} DN; rank r between epochs, clipped at 5 MAD: {np.corrcoef(cs[0][np.abs(core.ravel()) < 5*mad], cs[2][np.abs(core.ravel()) < 5*mad])[0, 1]:+.3f}')
bad = np.abs(zero - np.median(zero[8:24], axis=None)) > 5*mad
log(f'pixels beyond 5 MAD in rows 8-23, cols 16-335: {bad[8:24, 16:336].sum()}; at {[tuple(int(v) for v in x) for x in np.argwhere(bad[10:21, 85:150])[:6] + [10, 85]]}')
for r_ in range(11, 20):
    log(f'  row {r_}: median z {np.median(zero[r_, 85:150]):6.1f}, MAD {1.4826*np.median(np.abs(zero[r_, 85:150] - np.median(zero[r_, 85:150]))):5.1f}')
zero = np.where(bad, np.median(zero[8:24]), zero)
log(f'zero map, rows 10-20, cols 85-150: median {np.median(zero[s]):.1f}, sd {zero[s].std():.1f} DN; r between epochs {np.corrcoef(cs[0], cs[2])[0, 1]:+.3f}; difference between epochs sd {(cs[0] - cs[2]).std():.1f} DN')
col_z = zero[10:21].sum(0)
log(f'sum over 11 rows, column pattern about a 9-column median, cols 85-150: sd {np.std((col_z - median_filter(col_z, 9))[85:150]):.0f} DN')

# 2. estimator with each cause, no factor
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
fine = np.load(S.OUT)['fine']
_, _, _, rows, cols, _ = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
f4 = np.load(T/'flat4_pixels.npz')
a4 = np.where((f4['x2'] > 30e3) & (f4['x2'] < 46e3), f4['a'], 0.)
zc = zero[np.ix_(rows, cols)]
zc_hp = zc - median_filter(zc, size=(3, 15), mode='nearest')
A4 = a4[np.ix_(rows, cols)]
variants = {'shared curve': lambda x: L0(x),
            'zero map, clipped': lambda x: L0(x - zc),
            'zero map, clipped, fine pattern only': lambda x: L0(x - zc_hp),
            'clipped fine pattern + fast-lamp curves': lambda x: L0(x - zc_hp) + SC*A4*(np.asarray(x)/SC)**2}
orig = C.own_curve
base = None
hp = lambda y: y - median_filter(y, 9, mode='nearest')
for name, fn in variants.items():
    C.own_curve = lambda *_, fn=fn, **__: (lambda x: fn(np.asarray(x, float)))
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
    C.own_curve = orig
    orb = json.loads(str(r['orbit']))
    wl, reads, k = r['wl'], r['reads'], r['resp_a']/r['resp_b']
    use = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(r['flux'][0]))[0]
    tr = np.array([S.truth_for_bins(np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine)[0] for j in use])
    dd = np.array([C.fit_bin(r['flux'][:, j].astype(float), r['times'], orb, C.ORBITS['wasp39']['per'],
                             np.interp(wl[j], wide['centres'][ok], wide['q1'][ok]),
                             np.interp(wl[j], wide['centres'][ok], wide['q2'][ok]), 1)[:2] for j in use])
    W = wl[use]
    cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
    raw = cub(1e6*(dd[:, 0] - tr[:, 0]))
    wf = cub(1e6*(dd[:, 0]/k[use] - tr[:, 0]))
    err = 1e6*np.median(np.hypot(dd[:, 1], tr[:, 1]))
    kh = hp(k[use])
    if base is None:
        base = kh.copy()
    log(f'{name:40s}: no factor {raw.std():4.0f} ppm per column, with factor {wf.std():4.0f}, noise {err:3.0f}; factor pattern {1e2*kh.std():.2f}%, r with the shared-curve pattern {np.corrcoef(kh, base)[0, 1]:+.2f}; median factor {np.median(k[use]):.4f}')
    row = []
    for n in (2, 3, 4, 5):
        m = reads[use] == n
        row.append(f'{n} groups ({m.sum()}): no factor {raw[m].std():3.0f}, factor pattern {1e2*kh[m].std():.2f}%')
    log('    ' + ' | '.join(row))
(OUT/'causes.txt').write_text('\n'.join(lines) + '\n')
