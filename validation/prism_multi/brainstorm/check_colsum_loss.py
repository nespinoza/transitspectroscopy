"""One-parameter loss in the linearised column sum, to reach the reads after pixels fill. While a
pixel is full, its light is either collected by its neighbours or lost with probability beta:
    C'(t) = sum_r lam_r (1 - beta [r full at t]).
Fill times from each pixel's own ramp (linearised, up to the read before it stops). beta from the
column-sum increments; then the local slope at each read gives the response y_k = delta t_k C'(t_k).
WASP-39 b, all columns.
"""

import os, sys, glob

os.environ['PRISM_DATASETS'] = 'base'
sys.path.insert(0, 'prism_multi')
import numpy as np
import prism_share_model as M

T = 'runs/prism_multi/brainstorm/'
SC = 6e4
FX = float(sys.argv[1]) if len(sys.argv) > 1 else 55.0e3
e = np.load(T + 'lamp_own_curve.npy')
L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
rs, fi = [], []
for f in sorted(glob.glob('runs/prism_multi/ramps_wasp39_04101_*.npz')):
    a = np.load(f)
    rs.append(a['ramps'].astype(np.float32))
    fi.append(a['first_int'])
    rows, cols, block = a['rows'], a['cols'], int(a['block'])
R, fi = np.concatenate(rs), np.concatenate(fi)
cs = (cols >= 40) & (cols < 206)
R, cc = R[:, :, :, cs], cols[cs]


def med(a_, b_):
    k = (fi >= a_) & (fi + block <= b_)
    return np.median(R[k], axis=0), np.mean(fi[k] + block / 2)


pre, tp = med(1000, 8200)
post, tq = med(15900, 21500)
inn, ti = med(11240, 14240)
f_ = (ti - tp) / (tq - tp)
Xo = pre * (1 - f_) + post * f_
rsel = (rows >= 10) & (rows <= 20)
K = 5
t = np.arange(1, K + 1.0)
qo, qi = L(np.maximum(Xo, 0.0)), L(np.maximum(inn, 0.0))
bad = np.zeros(Xo.shape[1:], bool)
bad[list(rows).index(14), list(cc).index(125)] = True
bad[list(rows).index(21), list(cc).index(130)] = True
qo = np.where(bad[None], 0, qo)[:, rsel]
qi = np.where(bad[None], 0, qi)[:, rsel]
Xr = np.where(bad[None], 0, Xo)[:, rsel]
# light per pixel: rate over the reads before the pixel or a 4-neighbour approaches full
lam = qo[1] - qo[0]
# fill time per pixel: first read at or above FX, interpolated with the previous rate
qf = L(np.array(FX))
tf = np.full(Xr.shape[1:], np.inf)
for k in range(K):
    newly = (Xr[k] >= FX) & ~np.isfinite(tf)
    if k == 0:
        tf[newly] = qf / np.maximum(qo[0][newly] / t[0], 1.0)
    else:
        rate = qo[k - 1] - (qo[k - 2] if k >= 2 else 0.0)
        tf[newly] = (t[k - 1] + (qf - qo[k - 1]) / np.maximum(rate, 1.0))[newly]
print('pixels that fill', int(np.isfinite(tf).sum()), 'columns', int(np.isfinite(tf).any(0).sum()))
inc = np.diff(np.r_[np.zeros((1,) + qo.shape[1:]), qo], axis=0)
Cinc = inc.sum(1)  # (reads, columns)
Lam = np.median(Cinc[1:2], axis=0)
# fraction of each interval each pixel is full, weighted by its light
tt0 = np.r_[0.0, t[:-1]]
frac = np.stack([np.clip((t[k] - tf) / (t[k] - tt0[k]), 0, 1) for k in range(K)])  # (K, r, c)
lamr = np.where(frac.sum(0) > 0, np.maximum(qo[0] / t[0], lam), lam)  # own light
full_light = (frac * lamr).sum(1)  # (K, c)
cols_full = np.isfinite(tf).any(0)
# beta from the column-sum increments, reads 1+
A = full_light[1:][:, cols_full].ravel()
Y = (Lam[None] - Cinc[1:])[:, cols_full].ravel()
beta = (A * Y).sum() / (A * A).sum()
print(
    f'beta {beta:.3f}; rms of the column-sum increments about the law, as a fraction of the rate: '
    f'{np.std((Y - beta * A) / np.repeat(Lam[cols_full][None], K - 1, 0).ravel()):.4f} (without: '
    f'{np.std(Y / np.repeat(Lam[cols_full][None], K - 1, 0).ravel()):.4f})'
)
for k in range(1, K):
    d = (Lam - Cinc[k] - beta * full_light[k])[cols_full] / Lam[cols_full]
    print(
        f'  read {k}: law minus data, fraction of the rate: median {np.median(d):+.4f}, sd '
            f'{d.std():.4f}'
    )
# slope at each read and the response
isfull = np.stack([t[k] >= tf for k in range(K)])
S = Lam - beta * (isfull * lamr).sum(1)
y = (qo - qi).sum(1)
G = t[:, None] * S
soss = {o: np.load(M.RUNS / f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
P_, ars, bb = 4.0552842 * 86400.0, 11.390, 0.4498
tt = np.linspace(11240, 14240, 301) * 1.131
x_ = 2 * np.pi * ars / P_ * (tt - 12050 * 1.131)
mu = np.sqrt(np.clip(1 - bb**2 - x_**2, 0, 1))
sd = {}
for o in (2, 1):
    for ed, q, q1, q2 in zip(soss[o]['edges'][:-1], soss[o]['depth'], soss[o]['q1'], soss[o]['q2']):
        u1, u2 = 2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)
        sd[round(float(ed), 2)] = (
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
dep = np.array(
    [
        sd.get(round(float(edges[int(b)]), 2), np.nan) if 0 <= b < len(edges) else np.nan
        for b in binn
    ]
)
first_full = np.where(
    np.isfinite(tf).any(0), np.nanmin(np.where(np.isfinite(tf), tf, np.nan), axis=0), np.inf
)
print(
    'ratio of y to (SOSS depth) x t x law slope, cumulative, per read; columns grouped by '
        'first fill time'
)
for lo_, hi_ in ((1, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4), (4, 5), (5, 99), (99, np.inf)):
    m = (
        (first_full >= lo_) & (first_full < hi_) & np.isfinite(dep)
        if np.isfinite(hi_)
        else (~np.isfinite(first_full)) & np.isfinite(dep)
    )
    if m.sum() < 3:
        continue
    num, den = y[:, m].sum(1), (dep[m] * G[:, m]).sum(1)
    print(
        f'  fill at t {lo_}-{hi_}: n {m.sum():3d}: '
        + ' '.join(f'{num[k] / den[k]:.3f}' for k in range(K))
    )
print(
    'depth - SOSS when using reads up to and including read kmax in the column (increments, '
        'weights ~ 1/rate)'
)
for kmax in (1, 2, 3, 4):
    de, s_ = [], []
    for b, ed in enumerate(edges):
        m = binn == b
        if m.any() and round(float(ed), 2) in sd:
            iy = np.diff(np.r_[np.zeros((1, m.sum())), y[:, m]], axis=0)[: kmax + 1]
            ig = np.diff(np.r_[np.zeros((1, m.sum())), G[:, m]], axis=0)[: kmax + 1]
            v = np.maximum(Cinc[:, m][: kmax + 1], 100.0)
            de.append(1e6 * (iy * ig / v).sum() / (ig * ig / v).sum())
            s_.append(sd[round(float(ed), 2)] * 1e6)
    de, s_ = np.array(de), np.array(s_)
    res = de - s_
    print(f'  reads 0-{kmax}: mean {res.mean():6.0f} rms {res.std():5.0f}')
