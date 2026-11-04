"""Simplest estimator: linearise every pixel with one own curve, sum the rows of a column (transfers
and y jitter cancel), depth = 1 - C_in/C_out, weighting reads by their signal, at reads before any
pixel of the column reaches Xmax. No sharing model. Reset as zero point. Then the reads after that,
through the local slope of the linearised sum."""

import os, sys, glob

os.environ['PRISM_DATASETS'] = 'base'
sys.path.insert(0, 'prism_multi')
import numpy as np
from astropy.io import fits
import prism_share_model as M

T = 'runs/prism_multi/brainstorm/'
SC = 6e4
e_lamp = np.load(T + 'lamp_own_curve.npy')
RUN = 'runs/prism_multi'
rs, fi = [], []
for f in sorted(glob.glob(f'{RUN}/ramps_wasp39_04101_*.npz')):
    a = np.load(f)
    rs.append(a['ramps'].astype(np.float32))
    fi.append(a['first_int'])
    rows, cols, block = a['rows'], a['cols'], int(a['block'])
R, fi = np.concatenate(rs), np.concatenate(fi)
c0, c1 = 40, 206
cs = (cols >= c0) & (cols < c1)
R = R[:, :, :, cs]
cc = cols[cs]


def med(a_, b_):
    k = (fi >= a_) & (fi + block <= b_)
    return np.median(R[k], axis=0), np.mean(fi[k] + block / 2), k.sum()


pre, tp, _ = med(1000, 8200)
post, tq, _ = med(15900, 21500)
inn, ti, ni = med(11240, 14240)
in1, ti1, _ = med(11240, 12740)
in2, ti2, _ = med(12740, 14240)


def base_at(tc):
    f = (tc - tp) / (tq - tp)
    return pre * (1 - f) + post * f


rsel = np.nonzero((rows >= 10) & (rows <= 20))[0]
lin24 = fits.getdata(M.CRDS / 'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)[
    :, 64 + rows[0] : 64 + rows[-1] + 1, 1024 + c0 : 1024 + c1
]
L_lamp = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e_lamp))) * SC
c1p = np.where(lin24[1] == 0, 1, lin24[1])
L_px = lambda x: sum(lin24[k] / c1p * x**k for k in range(1, len(lin24)))
xs = np.linspace(500, 5.3e4, 120)
idx = np.argwhere(np.ones(lin24.shape[1:], bool))[::37]
Lm = np.mean(
    [sum(lin24[k, i, j] * xs**k for k in range(1, len(lin24))) / c1p[i, j] for i, j in idx], axis=0
)
Z = np.stack([(xs / SC) ** n for n in range(2, 7)], 1)
e24 = np.linalg.lstsq(Z, Lm / SC - xs / SC, rcond=None)[0]
L_24 = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e24))) * SC
# bins and SOSS at the flat bottom
soss = {o: np.load(M.RUNS / f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
P_, ars, bb = 4.0552842 * 86400.0, 11.390, 0.4498
tt = np.linspace(11240, 14240, 301) * 1.131
x_ = 2 * np.pi * ars / P_ * (tt - 12050 * 1.131)
mu = np.sqrt(np.clip(1 - bb**2 - x_**2, 0, 1))
sd = {}
for o in (2, 1):
    for e, q, er, q1, q2 in zip(
        soss[o]['edges'][:-1], soss[o]['depth'], soss[o]['error'], soss[o]['q1'], soss[o]['q2']
    ):
        u1, u2 = 2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)
        sd[round(float(e), 2)] = (
            float(q) * np.mean(1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)
        )
spec = np.load(M.RUNS / 'prism/spec_trunccrds_seg001.npz')
wl = np.full(len(cc), np.nan)
for j, c in enumerate(cc):
    i = np.nonzero(spec['x'] == c)[0]
    if len(i):
        wl[j] = spec['wavelengths'][i[0]]
binn = np.floor((wl - 0.60) / 0.04 + 1e-9)
edges = np.round(np.arange(0.60, 2.0801, 0.04), 2)
bad = np.zeros(R.shape[2:], bool)
for r_, c_ in ((14, 125), (21, 130)):
    bad[list(rows).index(r_), list(cc).index(c_)] = True
K = 5
t = np.arange(1, K + 1.0)


def report(depths, d1, d2, label):
    e = np.array([x[0] for x in depths])
    wv = e + 0.02
    d = np.array([x[1] for x in depths])
    dd1 = np.array([x[1] for x in d1])
    dd2 = np.array([x[1] for x in d2])
    s = np.array([sd[round(float(x), 2)] * 1e6 for x in e])
    txt = []
    for lo, hi in ((0.6, 2.08), (0.86, 1.7), (1.0, 1.5)):
        k = (wv > lo) & (wv < hi)
        res = d[k] - s[k]
        cu = res - np.polyval(np.polyfit(wv[k], res, 3), wv[k])
        txt.append(
            f'{lo}-{hi}: mean {res.mean():5.0f} rms {res.std():4.0f} about cubic '
                f'{cu.std():4.0f} noise {((dd1[k] - dd2[k]) / 2).std():4.0f}'
        )
    print(f'{label:44s} ' + ' | '.join(txt), flush=True)
    return np.c_[e, d, s]


out = {}
for cname, L in (('lamp own curve', L_lamp), ('0024 mean', L_24), ('0024 per pixel', L_px)):
    for Xmax in (46e3, 50e3, 53e3):
        Xo = base_at(ti)
        # reads allowed per column: no pixel of the column or its neighbours above Xmax
        peak = np.where(bad, 0, Xo)[:, rsel].max(1)  # (reads, cols)
        pk = np.maximum(np.maximum(peak, np.roll(peak, 1, 1)), np.roll(peak, -1, 1))
        allowed = pk < Xmax
        res = {}
        for nm, xin, tc in (('all', inn, ti), ('1', in1, ti1), ('2', in2, ti2)):
            qo, qi = L(np.maximum(base_at(tc), 0.0)), L(np.maximum(xin, 0.0))
            Co = np.where(bad[None], 0, qo)[:, rsel].sum(1)
            Ci = np.where(bad[None], 0, qi)[:, rsel].sum(1)
            rows_ = []
            for b, ed in enumerate(edges):
                m = binn == b
                if m.any() and round(float(ed), 2) in sd:
                    # weights ~ t for a line through the origin
                    w = (allowed[:, m]) * t[:, None]
                    # columns with no allowed read fall back to read 0
                    w[0] = np.where(w.sum(0) == 0, 1.0, w[0])
                    rows_.append(
                        (float(ed), 1e6 * (1 - (w * Ci[:, m]).sum() / (w * Co[:, m]).sum()))
                    )
            res[nm] = rows_
        tab = report(res['all'], res['1'], res['2'], f'{cname}, reads below {Xmax / 1e3:.0f} kDN')
        out[f'{cname}_{int(Xmax / 1e3)}'] = tab
    print()
np.savez(T + 'colsum_lin.npz', **{k.replace(' ', '_'): v for k, v in out.items()})

# ---------- reads after the first full pixel: time stretch of the linearised column sum
print(
    '\n=== after the first full pixel: y_k = delta t_k C\'(t_k), linearised column sum, lamp curve'
)
L = L_lamp
Xo = base_at(ti)
qo, qi = L(np.maximum(Xo, 0.0)), L(np.maximum(inn, 0.0))
Co = np.where(bad[None], 0, qo)[:, rsel].sum(1)
Ci = np.where(bad[None], 0, qi)[:, rsel].sum(1)
y = Co - Ci
rk = np.diff(np.r_[np.zeros((1, Co.shape[1])), Co], axis=0)
rk[0] = rk[1]  # first increment carries the offset of the first read
s = np.zeros_like(Co)
s[0] = rk[1]
for k in range(1, K - 1):
    s[k] = 0.5 * (rk[k] + rk[k + 1])
s[K - 1] = rk[K - 1] + 0.5 * (rk[K - 1] - rk[K - 2])
G = t[:, None] * s
dep_col = np.array(
    [
        sd.get(round(float(edges[int(b)]), 2), np.nan) if 0 <= b < len(edges) else np.nan
        for b in binn
    ]
)
peak = np.where(bad, 0, Xo)[:, rsel].max(1)
first = np.where((peak > 53e3).any(0), (peak > 53e3).argmax(0), 9)
print(
    'first read with a pixel above 53 kDN: columns per case',
    {int(f): int((first == f).sum()) for f in np.unique(first)},
)
print(
    'ratio of y to (SOSS depth) x t x slope, cumulative, per read; columns grouped by that '
        'first read (flux-weighted):'
)
for f in (1, 2, 3, 4, 9):
    m = (first == f) & np.isfinite(dep_col)
    if m.sum() < 3:
        continue
    num = y[:, m].sum(1)
    den = (dep_col[m] * G[:, m]).sum(1)
    inc_num = np.diff(np.r_[0.0, num])
    inc_den = np.diff(np.r_[0.0, den])
    print(
        f'  first full read {f}: n {m.sum():3d}: cumulative '
        + ' '.join(f'{num[k] / den[k]:.3f}' for k in range(K))
        + '   increments '
        + ' '.join(f'{inc_num[k] / inc_den[k]:.3f}' for k in range(K))
    )
# depth per bin from the last read, and jointly, against the reads-before estimator
for label, reads in (
    ('reads 0-2', [0, 1, 2]),
    ('reads 0-3', [0, 1, 2, 3]),
    ('all five reads', [0, 1, 2, 3, 4]),
):
    rows_ = {}
    for nm, xin, tc in (('all', inn, ti), ('1', in1, ti1), ('2', in2, ti2)):
        qo_, qi_ = L(np.maximum(base_at(tc), 0.0)), L(np.maximum(xin, 0.0))
        Co_ = np.where(bad[None], 0, qo_)[:, rsel].sum(1)
        Ci_ = np.where(bad[None], 0, qi_)[:, rsel].sum(1)
        y_ = Co_ - Ci_
        out_ = []
        for b, ed in enumerate(edges):
            m = binn == b
            if m.any() and round(float(ed), 2) in sd:
                inc_y = np.diff(np.r_[np.zeros((1, m.sum())), y_[:, m]], axis=0)[reads]
                inc_g = np.diff(np.r_[np.zeros((1, m.sum())), G[:, m]], axis=0)[reads]
                var_ = np.maximum(
                    np.diff(np.r_[np.zeros((1, m.sum())), Co[:, m]], axis=0)[reads], 100.0
                )
                out_.append(
                    (float(ed), 1e6 * (inc_y * inc_g / var_).sum() / (inc_g**2 / var_).sum())
                )
        rows_[nm] = out_
    report(rows_['all'], rows_['1'], rows_['2'], f'stretch of the column sum, {label}')
