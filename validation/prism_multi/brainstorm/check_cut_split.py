"""Group cut, flat-bottom estimator: noise and systematics from halves of the flat bottom; reset as
zero point against slopes only; OOT baseline median against a line through pre and post."""

import os, sys, glob

os.environ['PRISM_DATASETS'] = 'base'
sys.path.insert(0, 'prism_multi')
import numpy as np
from astropy.io import fits
import prism_share_model as M

RUN = 'runs/prism_multi'
rs, fi = [], []
for f in sorted(glob.glob(f'{RUN}/ramps_wasp39_04101_*.npz')):
    a = np.load(f)
    rs.append(a['ramps'].astype(np.float32))
    fi.append(a['first_int'])
    rows, cols, block = a['rows'], a['cols'], int(a['block'])
R, fi = np.concatenate(rs), np.concatenate(fi)
c0, c1 = 40, 206
R = R[:, :, :, (cols >= c0) & (cols < c1)]
cc = cols[(cols >= c0) & (cols < c1)]
rsel = (rows >= 10) & (rows <= 20)
lin = fits.getdata(M.CRDS / 'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
lin = lin[:, 64 + rows[0] : 64 + rows[-1] + 1, 1024 + c0 : 1024 + c1]
crds = lambda x: sum(lin[k] * x**k for k in range(1, len(lin)))
kept = np.load(M.RUNS / 'prism/trunc_groups.npy')[rows[0] : rows[-1] + 1, c0:c1].astype(int)
t = np.arange(1, 6.0)[:, None, None]


def lam0(x):
    q = crds(x)
    u = t <= np.maximum(kept, 1)[None]
    return np.where(u, q * t, 0).sum(0) / np.where(u, t**2, 0).sum(0)


def lamd(x):
    q = crds(x)
    u = t <= kept[None]
    n = u.sum(0)
    tb = (u * t).sum(0) / np.maximum(n, 1)
    qb = (u * q).sum(0) / np.maximum(n, 1)
    s = (u * (q - qb) * (t - tb)).sum(0) / np.maximum((u * (t - tb) ** 2).sum(0), 1e-9)
    return np.where(n >= 2, s, np.where(kept >= 1, q[0], 0.0))


def med(a, b):
    m = (fi >= a) & (fi + block <= b)
    return np.median(R[m], axis=0), np.mean(fi[m] + block / 2)


pre, tp = med(1000, 8200)
post, tq = med(15900, 21500)
in1, ti1 = med(11240, 12740)
in2, ti2 = med(12740, 14240)
inn, ti = med(11240, 14240)
oot_all = np.median(
    R[((fi >= 1000) & (fi + block <= 8200)) | ((fi >= 15900) & (fi + block <= 21500))], axis=0
)


def base_at(tc):
    f = (tc - tp) / (tq - tp)
    return pre * (1 - f) + post * f


# bins
spec = np.load(M.RUNS / 'prism/spec_trunccrds_seg001.npz')
wl = np.full(len(cc), np.nan)
for j, c in enumerate(cc):
    i = np.nonzero(spec['x'] == c)[0]
    if len(i):
        wl[j] = spec['wavelengths'][i[0]]
edges = np.round(np.arange(0.60, 2.0801, 0.04), 2)
binn = np.floor((wl - 0.60) / 0.04 + 1e-9)
soss = {o: np.load(M.RUNS / f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
sd = {
    round(float(e), 2): (float(q), float(er))
    for o in (2, 1)
    for e, q, er in zip(soss[o]['edges'][:-1], soss[o]['depth'], soss[o]['error'])
}


def depths(fn, xin, xout):
    li, lo = fn(xin)[rsel], fn(xout)[rsel]
    out = []
    for k, e in enumerate(edges):
        m = binn == k
        if m.any() and round(float(e), 2) in sd:
            out.append((float(e), 1e6 * (1 - li[:, m].sum() / lo[:, m].sum())))
    return np.array(out)


for label, fn in (('reset as zero point', lam0), ('slopes only', lamd)):
    for bl, bfun in (('line baseline', base_at), ('median OOT', lambda tc: oot_all)):
        d = depths(fn, inn, bfun(ti))
        d1 = depths(fn, in1, bfun(ti1))
        d2 = depths(fn, in2, bfun(ti2))
        e = d[:, 0]
        w = e + 0.02
        s = np.array([sd[round(float(x), 2)][0] * 1e6 for x in e])
        se = np.array([sd[round(float(x), 2)][1] * 1e6 for x in e])
        for lo_w, hi_w in ((0.6, 2.08), (0.86, 2.08), (1.0, 1.7)):
            m = (w > lo_w) & (w < hi_w)
            res = d[m, 1] - s[m]
            c = res - np.polyval(np.polyfit(w[m], res, 3), w[m])
            half = (d1[m, 1] - d2[m, 1]) / 2
            r1 = d1[m, 1] - s[m]
            r2 = d2[m, 1] - s[m]
            r1 = r1 - np.polyval(np.polyfit(w[m], r1, 3), w[m])
            r2 = r2 - np.polyval(np.polyfit(w[m], r2, 3), w[m])
            cov = np.mean(r1 * r2)
            print(
                f'{label:20s} {bl:14s} {lo_w}-{hi_w}: {m.sum():2d} bins mean '
                f'{res.mean():5.0f} rms {res.std():4.0f} about cubic {c.std():4.0f}; '
                f'noise from halves {half.std():4.0f}, SOSS err {np.median(se):3.0f}; '
                f'cov(r1,r2)^0.5 {np.sign(cov) * abs(cov) ** 0.5:5.0f} '
                f'(systematic incl. SOSS)'
            )

# per-bin products for the figure (line baseline, 0.04 micron bins)
z_ = depths(lam0, inn, base_at(ti))
s_ = depths(lamd, inn, base_at(ti))
np.savez(
    'runs/prism_multi/brainstorm/cut_split.npz', edges=z_[:, 0], zero=z_[:, 1], slopes=s_[:, 1]
)
