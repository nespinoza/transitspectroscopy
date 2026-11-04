"""E6 of cloude_brainstorming.md: the sharing coefficient from noise. In uniform light at a stellar
rate (FLAT4, 500 integrations of two reads) a chance excess of charge in pixel p at read 0
pushes later charge to its neighbours q, so read 0 of p and the increment of q are correlated:
    cov(X0_p, D_q) = a var(Q_p) lambda dt = a (X0/g) D
This needs no slit edge, and linear capacitive coupling does not enter (Hirata & Choi 2020). It
also separates directions. The lamp's flicker is removed as the first principal components
first. Run from validation/ with -I.
"""

import os

import numpy as np
from astropy.io import fits

B = 'runs/prism_multi/brainstorm/'
LAMP = B + 'lamp'
CR = os.path.expanduser('~/crds_cache/references/jwst/nirspec')
GAIN = 1.4
FILES = [
    'jw01123001001_02109_00001',
    'jw01486001001_01202_00001',
    'jw04458001001_02102_00001',
    'jw06647001001_01203_00001',
    'jw09275001001_01203_00001',
    'jw12554001001_01203_00001',
]
sb = fits.getdata(f'{CR}/jwst_nirspec_superbias_0299.fits', 'SCI').astype(np.float32)
OFFS = {
    'row+1': (1, 0),
    'col+1': (0, 1),
    'diag': (1, 1),
    'diag-': (1, -1),
    'row+2': (2, 0),
    'col+2': (0, 2),
    'row+3': (3, 0),
}
BINS = ((6e3, 12e3), (12e3, 18e3), (18e3, 24e3), (24e3, 28e3))
ROWS = np.arange(10, 19)
store = {(k, b): [] for k in list(OFFS) + ['own', 'v_ratio'] for b in range(len(BINS))}
for fs in FILES:
    c = fits.getdata(f'{LAMP}/{fs}.fits', 'SCI').astype(np.float32) - sb
    c -= np.median(c[:, :, list(range(0, 4)) + list(range(28, 32))], axis=2, keepdims=True)
    x0, d = c[:, 0], c[:, 1] - c[:, 0]
    del c
    mx, md = np.median(x0, axis=0), np.median(d, axis=0)
    mask = np.zeros(mx.shape, bool)
    mask[6:24, 95:330] = md[6:24, 95:330] > 2e3

    def clean(a, n_modes=4):
        r = a - np.median(a, axis=0)
        # outliers per pixel (cosmic rays): set to zero
        s = 1.4826 * np.median(np.abs(r), axis=0)
        good = np.abs(r) < 5 * np.maximum(s, 5.0)
        r = np.where(good, r, 0.0)
        v = r[:, mask]
        u, sv, vt = np.linalg.svd(v, full_matrices=False)
        v = v - (u[:, :n_modes] * sv[:n_modes]) @ vt[:n_modes]
        r[:, mask] = v
        return r, good

    rx, gx = clean(x0)
    rd, gd = clean(d)
    for b, (lo, hi) in enumerate(BINS):
        pix = np.zeros(mx.shape, bool)
        pix[np.ix_(ROWS, np.arange(95, 330))] = True
        pix &= (mx >= lo) & (mx < hi)
        # uniform neighbourhood only
        for name, (dy, dx) in list(OFFS.items()) + [('own', (0, 0))]:
            ii, jj = np.nonzero(pix)
            uni = np.abs(md[ii + dy, jj + dx] / md[ii, jj] - 1) < 0.1
            ii, jj = ii[uni], jj[uni]
            if len(ii) < 20:
                continue
            g1 = gx[:, ii, jj] & gd[:, ii + dy, jj + dx]
            c1 = np.sum(rx[:, ii, jj] * rd[:, ii + dy, jj + dx] * g1, axis=0) / g1.sum(0)
            a1 = c1 * GAIN / (mx[ii, jj] * md[ii + dy, jj + dx])
            if dy or dx:
                g2 = gx[:, ii + dy, jj + dx] & gd[:, ii, jj]
                c2 = np.sum(rx[:, ii + dy, jj + dx] * rd[:, ii, jj] * g2, axis=0) / g2.sum(0)
                a2 = c2 * GAIN / (mx[ii + dy, jj + dx] * md[ii, jj])
                a1 = np.r_[a1, a2]
            store[(name, b)].append(a1)
    print(fs[:7], 'done', flush=True)
print('a (1e-6 per DN) per direction and first-read charge: mean +- standard error')
for name in list(OFFS) + ['own']:
    txt = []
    for b, (lo, hi) in enumerate(BINS):
        if store[(name, b)]:
            v = np.concatenate(store[(name, b)])
            txt.append(
                f'{lo / 1e3:.0f}-{hi / 1e3:.0f}k: {1e6 * np.mean(v):+6.3f} +- '
                    f'{1e6 * np.std(v) / np.sqrt(len(v)):.3f}'
            )
    print(f'  {name:7s} ' + ' | '.join(txt))
print(
    '(own: cov(X0_p, D_p): includes read noise of X0, -sigma_read^2, own curve and loss to '
        'neighbours)'
)
