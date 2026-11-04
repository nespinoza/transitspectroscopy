"""Zero-parameter test: own curve and sharing from the lamp only; nothing fitted to any star except
the light map, taken from the first read. Depths of WASP-39 b from the reads before hand-off against
SOSS (SOSS scaled to the flat-bottom depth with its own limb darkening)."""

import os, sys, glob

os.environ['PRISM_DATASETS'] = 'base'
sys.path.insert(0, 'prism_multi')
import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares
import prism_share_model as M

T = 'runs/prism_multi/brainstorm/'
SC = 6e4
e_lamp = np.load(T + 'lamp_own_curve.npy')
# --- sharing from the lamp edges, in the linearised domain
d = np.load(T + 'lamp_meds.npz')
gx = np.linspace(0, 1.3, 3001)


def make(e):
    lx = gx + sum(c * gx ** (n + 2) for n, c in enumerate(e))
    g = lambda s: np.interp(s / SC, lx, gx) * SC
    L = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
    return g, L


g_l, L_l = make(e_lamp)
m = np.mean([d[k] for k in ('2024', '2025', '2026')], axis=0)
K = m.shape[0]
tl = np.arange(K) + 1.0
rate0 = (m[10] - m[0]) / 10
good = np.nonzero(np.median(rate0[9:21], axis=0) > 300)[0]
ql = L_l(np.maximum(m - m[0] + rate0, 0.0))
rows_e = np.array([5, 6, 7, 8, 9, 20, 21, 22, 23, 24])
tb = [(5, 25), (25, 45), (45, 65), (65, 85), (85, 109)]
obs = np.array(
    [[np.median((ql[b, i, good] - ql[a, i, good]) / (b - a)) for a, b in tb] for i in range(32)]
)  # row, time bin: median over columns


def edge_model(p):
    a1, a2 = p[0] * 1e-6, p[1] * 1e-7
    # light per row from the linearised early rate, iterated (sharing at early times is small)
    lam = obs[:, 0].copy()
    for _ in range(4):
        Q = lam[None] * tl[:, None]
        S = (
            Q
            - a1 / 4 * (2 * Q**2 - np.roll(Q**2, 1, 1) - np.roll(Q**2, -1, 1))
            - a2 / 4 * (2 * Q**2 - np.roll(Q**2, 2, 1) - np.roll(Q**2, -2, 1))
        )
        mod = np.array([[(S[b, i] - S[a, i]) / (b - a) for a, b in tb] for i in range(32)])
        lam = lam * np.where(mod[:, 0] > 1, obs[:, 0] / np.maximum(mod[:, 0], 1e-3), 1.0)
    return mod


fit = least_squares(lambda p: (edge_model(p) - obs)[rows_e].ravel(), [2.0, 1.0], diff_step=0.05)
a1, a2 = fit.x[0] * 1e-6, fit.x[1] * 1e-7
J_ = fit.jac
cov = np.linalg.inv(J_.T @ J_) * np.mean(fit.fun**2)
print(
    f'lamp edge law: a1 {a1 * 1e6:.3f}e-6 +- {np.sqrt(cov[0, 0]):.3f}e-6 /DN, a2 '
        f'{a2 * 1e7:.2f}e-7 +- {np.sqrt(cov[1, 1]):.2f}e-7; residual rms {fit.fun.std():.2f} '
            f'DN/group (no sharing {((edge_model([0, 0]) - obs)[rows_e]).std():.2f})'
)
print('   row, time-bin change late-early (DN/group): data, model')
mod = edge_model(fit.x)
for i in rows_e:
    print(f'   {i:2d}: {obs[i, -1] - obs[i, 0]:7.2f} {mod[i, -1] - mod[i, 0]:7.2f}')
# --- the star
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


pre, tp, np_ = med(1000, 8200)
post, tq, nq = med(15900, 21500)
inn, ti, ni = med(11240, 14240)
f = (ti - tp) / (tq - tp)
base = pre * (1 - f) + post * f
y = base - inn
zero = np.zeros((1,) + base.shape[1:])
yi = np.diff(np.r_[zero, y], axis=0)
Xo = base
var_int = 2 * 7.1**2 + np.maximum(np.diff(np.r_[zero, Xo], axis=0), 10.0) / 1.4
var = var_int * (np.pi / 2) * (1 / (ni * block) + 1 / ((np_ + nq) * block))
kept = np.load(M.RUNS / 'prism/trunc_groups.npy')[rows[0] : rows[-1] + 1, c0:c1].astype(int)
K_s = 5
tau = -0.01
t = np.arange(1, K_s + 1.0)[:, None, None] + tau
rsel = (rows >= 10) & (rows <= 20)
lin24 = fits.getdata(M.CRDS / 'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)[
    :, 64 + rows[0] : 64 + rows[-1] + 1, 1024 + c0 : 1024 + c1
]
# mean 0024 curve in the same polynomial form
xs = np.linspace(500, 5.3e4, 120)
Ls = []
idx = np.argwhere(rate0[rows[0] : rows[-1] + 1, c0:c1] > -1e9)[::37]
Lm = np.mean(
    [
        sum(lin24[k, i, j] * xs**k for k in range(1, lin24.shape[0])) / lin24[1, i, j]
        for i, j in idx
    ],
    axis=0,
)
Z = np.stack([(xs / SC) ** n for n in range(2, 7)], 1)
e_24 = np.linalg.lstsq(Z, Lm / SC - xs / SC, rcond=None)[0]


def forward(lam, g, a):
    Q = lam[None] * t
    Q2 = Q**2
    S = (
        Q
        - a[0] / 4 * (2 * Q2 - np.roll(Q2, 1, 1) - np.roll(Q2, -1, 1))
        - a[1] / 4 * (2 * Q2 - np.roll(Q2, 2, 1) - np.roll(Q2, -2, 1))
    )
    return g(S)


def light(g, L, a):
    """light map from the first read and, in pixels well below the knee, the first two reads"""
    S0 = L(np.maximum(Xo[0], 0.0))
    lam = S0 / t[0]
    for _ in range(8):
        mod = forward(lam, g, a)
        lam = lam * np.where(mod[0] > 30, Xo[0] / np.maximum(mod[0], 1.0), 1.0)
    return lam


soss = {o: np.load(M.RUNS / f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
sd = {}
P_, ars, bb = 4.0552842 * 86400.0, 11.390, 0.4498
tt = np.linspace(11240, 14240, 301) * 1.131
t0 = 12050 * 1.131
x = 2 * np.pi * ars / P_ * (tt - t0)
z = np.sqrt(bb**2 + x**2)
mu = np.sqrt(np.clip(1 - z**2, 0, 1))
for o in (2, 1):
    for e, q, er, q1, q2 in zip(
        soss[o]['edges'][:-1], soss[o]['depth'], soss[o]['error'], soss[o]['q1'], soss[o]['q2']
    ):
        u1, u2 = 2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)
        fac = np.mean(1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)
        sd[round(float(e), 2)] = (float(q) * fac, float(er) * fac, fac)
spec = np.load(M.RUNS / 'prism/spec_trunccrds_seg001.npz')
wl = np.full(len(cc), np.nan)
for j, c in enumerate(cc):
    i = np.nonzero(spec['x'] == c)[0]
    if len(i):
        wl[j] = spec['wavelengths'][i[0]]
binn = np.floor((wl - 0.60) / 0.04 + 1e-9)
edges = np.round(np.arange(0.60, 2.0801, 0.04), 2)
bad = (
    fits.getdata(M.CRDS / 'jwst_nirspec_linearity_0024.fits', 'DQ')[
        64 + rows[0] : 64 + rows[-1] + 1, 1024 + c0 : 1024 + c1
    ]
    != 0
)
for r_, c_ in ((14, 125), (21, 130), (9, 257)):
    if r_ in rows and c_ in cc:
        bad[list(rows).index(r_), list(cc).index(c_)] = True
grp = np.arange(K_s)[:, None, None] * np.ones((1,) + base.shape[1:])


def est(g, L, a, mask, label, d0=0.0225, verbose=True):
    lam = light(g, L, a)
    Jc = (forward(lam, g, a) - forward(lam * (1 - d0), g, a)) / d0
    Ji = np.diff(np.r_[zero, Jc], axis=0)
    w = mask / var
    out = []
    for b, e in enumerate(edges):
        cols_b = binn == b
        if cols_b.any() and round(float(e), 2) in sd:
            s = (w[:, :, cols_b] * Ji[:, :, cols_b] * yi[:, :, cols_b]).sum()
            n = (w[:, :, cols_b] * Ji[:, :, cols_b] ** 2).sum()
            out.append(
                (
                    float(e),
                    s / n * 1e6,
                    1e6 / np.sqrt(n),
                    sd[round(float(e), 2)][0] * 1e6,
                    sd[round(float(e), 2)][1] * 1e6,
                )
            )
    o = np.array(out)
    wv = o[:, 0] + 0.02
    txt = []
    for lo, hi in ((0.6, 2.08), (0.86, 1.7), (1.0, 1.5)):
        k = (wv > lo) & (wv < hi)
        res = o[k, 1] - o[k, 3]
        c = res - np.polyval(np.polyfit(wv[k], res, 3), wv[k])
        txt.append(
            f'{lo}-{hi}: mean {res.mean():5.0f} rms {res.std():4.0f} about cubic '
                f'{c.std():4.0f} (err {np.median(o[k, 2]):3.0f})'
        )
    print(f'{label:46s} ' + ' | '.join(txt), flush=True)
    return o, Jc, Ji, lam


use = np.broadcast_to(rsel[None, :, None] & ~bad[None], grp.shape)
keptm = grp < np.maximum(kept, 1)[None]
g_24, L_24 = make(e_24)
print(
    'recorded/linear of the mean 0024 curve at 20, 40 kDN',
    [round(float(x_ / L_24(np.array(x_))), 4) for x_ in (2e4, 4e4)],
    'lamp',
    [round(float(x_ / L_l(np.array(x_))), 4) for x_ in (2e4, 4e4)],
)
results = {}
for name, g, L, a in (
    ('0024 mean, no sharing', g_24, L_24, (0, 0)),
    ('0024 mean + lamp edge sharing', g_24, L_24, (a1, a2)),
    ('lamp own curve, no sharing', g_l, L_l, (0, 0)),
    ('lamp own curve + lamp edge sharing', g_l, L_l, (a1, a2)),
):
    o, Jc, Ji, lam = est(g, L, a, use & keptm, name)
    results[name] = (o, Jc, Ji)
    # J error by read: y/(depth J) with the depth from SOSS flat-bottom per column
    dep = np.zeros(len(cc))
    for b, e in enumerate(edges):
        if round(float(e), 2) in sd:
            dep[binn == b] = sd[round(float(e), 2)][0]
    txt = []
    for k in range(K_s):
        for rn, sel in (('core', None),):
            mk = use[k] & keptm[k] & (dep > 0)
            bright = mk & (np.abs(Ji[k]) > 2000)
            faint = mk & (np.abs(Ji[k]) <= 2000)
            for nm, mm in (('bright', bright), ('faint', faint)):
                if mm.sum() > 10:
                    wj = 1 / var[k][mm]
                    pred = (dep[None] * np.ones_like(yi[k]))[mm] * Ji[k][mm]
                    ratio = (wj * yi[k][mm] * pred).sum() / (wj * pred**2).sum()
                    sig = 1 / np.sqrt((wj * pred**2).sum())
                    txt.append(f'r{k} {nm} {ratio:.3f}+-{sig:.3f} (n{mm.sum()})')
    print('      data/model response in reads before hand-off: ' + '; '.join(txt))
# reference: per-pixel CRDS cut, zero point (as in the flat-bottom benchmark), same SOSS scaling
t_c = np.arange(1, 6.0)[:, None, None]
crds = lambda x: sum(lin24[k] * x**k for k in range(1, len(lin24)))


def lam0(x):
    q = crds(x)
    u = t_c <= np.maximum(kept, 1)[None]
    return np.where(u, q * t_c, 0).sum(0) / np.where(u, t_c**2, 0).sum(0)


lo, li = lam0(base)[rsel], lam0(inn)[rsel]
rows_ = []
for b, e in enumerate(edges):
    k = binn == b
    if k.any() and round(float(e), 2) in sd:
        rows_.append(
            (float(e), 1e6 * (1 - li[:, k].sum() / lo[:, k].sum()), sd[round(float(e), 2)][0] * 1e6)
        )
o = np.array(rows_)
wv = o[:, 0] + 0.02
cut_txt = []
for a_, b_ in ((0.6, 2.08), (0.86, 1.7), (1.0, 1.5)):
    k_ = (wv > a_) & (wv < b_)
    res_ = o[k_, 1] - o[k_, 2]
    cub_ = res_ - np.polyval(np.polyfit(wv[k_], res_, 3), wv[k_])
    cut_txt.append(f'{a_}-{b_}: mean {res_.mean():5.0f} rms {res_.std():4.0f} about cubic '
                   f'{cub_.std():4.0f}')
print('per-pixel CRDS 0024 cut (zero point):           ' + ' | '.join(cut_txt))
print('SOSS flat-bottom factor', {k: round(sd[k][2], 3) for k in (0.64, 1.0, 1.2, 1.6, 2.0)})
np.savez(
    T + 'lamp_test.npz',
    **{k.replace(' ', '_').replace(',', ''): v[0] for k, v in results.items()},
    cut=o,
    a=np.array([a1, a2]),
)

# ---------- variants: per-pixel 0024 + sharing, a1 scan, noise from halves of the flat bottom
print('\n=== variants')
c1 = lin24[1]
ck = lin24 / np.where(c1 == 0, 1, c1)[None]


def Lp(x):
    return sum(ck[k] * x**k for k in range(1, len(ck)))


def dLp(x):
    return sum(k * ck[k] * x ** (k - 1) for k in range(1, len(ck)))


def gp(s):
    x = np.clip(s * 0.95, 0, 7e4)
    for _ in range(12):
        x = np.clip(x - (Lp(x) - s) / np.maximum(dLp(x), 0.2), 0, 7e4)
    return x


def lp_clip(x):
    return Lp(np.maximum(x, 0.0))


in1, ti1, n1 = med(11240, 12740)
in2, ti2, n2 = med(12740, 14240)


def base_at(tc):
    f_ = (tc - tp) / (tq - tp)
    return pre * (1 - f_) + post * f_


yi1 = np.diff(np.r_[zero, base_at(ti1) - in1], axis=0)
yi2 = np.diff(np.r_[zero, base_at(ti2) - in2], axis=0)


def est2(g, L, a, mask, label, d0=0.0225):
    lam = light(g, L, a)
    Jc = (forward(lam, g, a) - forward(lam * (1 - d0), g, a)) / d0
    Ji = np.diff(np.r_[zero, Jc], axis=0)
    w = mask / var
    rows__ = []
    for b, e in enumerate(edges):
        k = binn == b
        if k.any() and round(float(e), 2) in sd:
            n = (w[:, :, k] * Ji[:, :, k] ** 2).sum()
            f = lambda yy: (w[:, :, k] * Ji[:, :, k] * yy[:, :, k]).sum() / n * 1e6
            rows__.append(
                (float(e), f(yi), f(yi1), f(yi2), 1e6 / np.sqrt(n), sd[round(float(e), 2)][0] * 1e6)
            )
    o = np.array(rows__)
    wv = o[:, 0] + 0.02
    txt = []
    for lo_, hi_ in ((0.6, 2.08), (0.86, 1.7), (1.0, 1.5)):
        k = (wv > lo_) & (wv < hi_)
        res = o[k, 1] - o[k, 5]
        cu = res - np.polyval(np.polyfit(wv[k], res, 3), wv[k])
        half = (o[k, 2] - o[k, 3]) / 2
        txt.append(
            f'{lo_}-{hi_}: mean {res.mean():5.0f} about cubic {cu.std():4.0f}, noise from '
                f'halves {half.std():4.0f}'
        )
    print(f'{label:40s} ' + ' | '.join(txt), flush=True)
    return o


for nm, a_ in (('per-pixel 0024, no sharing', (0, 0)), ('per-pixel 0024 + lamp sharing', (a1, a2))):
    op = est2(gp, lp_clip, a_, use & keptm, nm)
for a_ in (0.0, 1e-6, 1.5e-6, 2.1e-6, 2.5e-6, 3e-6):
    est2(g_24, L_24, (a_, 0.0), use & keptm, f'mean 0024, a1 = {a_ * 1e6:.1f}e-6')
for a_ in (1.5e-6, 2.1e-6, 2.5e-6):
    est2(gp, lp_clip, (a_, 0.0), use & keptm, f'per-pixel 0024, a1 = {a_ * 1e6:.1f}e-6')
np.savez(T + 'lamp_test_pp.npz', o=op)
