"""The response curve from lamp ramps in group differences: the curve that makes every pixel's gains flat.

Concept. A read X (counts above the reset level) is a bent version of the charge collected; the linearisation
Q(X) = X (1 + h(X)), h(X) = sum_n c_n u^(n+1), u = X/SC, undoes the bend. Under constant light the linearised
gains Q(X_k) - Q(X_(k-1)) are all equal to the pixel's rate F. That condition is linear in the coefficients:
  dX_k = F (1 + g_k) - sum_n c_n d[X u^(n+1)]_k
with F free per pixel and integration (removed by taking each pixel's mean out), and g_k an optional term per
group shared by all pixels (persistence released from the previous ramp, which follows time since reset, not
counts; separable from h because the columns span rates of 25-460 DN/group). The level X enters only as the
argument of the curve, so it needs ~20 DN accuracy: per pixel, X = read - (X1 - median early gain).
Nothing that is constant through the ramp (reset level, superbias, row sweep) enters the fit.

Fits (rows 8-21, columns 16-335, reads below LMAX, 1/f removed with the median of dark rows 0-4 per read):
  A  integration 1 of each epoch (no previous ramp), no g_k;
  B  integration 1, with g_k (groups 2-30): is there any time term without a previous ramp?
  C  integrations 2-10, with g_k: the persistence profile, and whether the curve agrees with A;
  D  integrations 2-10, no g_k (as the old lamp curve, which was fitted on medians of all 10).
For each: coefficients, the curve against the old one, and residual gains by group and rate class.
  python prism_multi/diff_lamp_curve.py   (from validation/)
Output: runs/prism_multi/diff/lamp_curve_diff.npz, .txt
"""
import glob
from pathlib import Path

import numpy as np
from astropy.io import fits

OUT = Path('runs/prism_multi/diff')
OUT.mkdir(parents=True, exist_ok=True)
SC = 6e4
NC = 4                                   # h has u^1..u^4, as the old curve
E_OLD = np.load('runs/prism_multi/brainstorm/lamp_own_curve.npy')
ROWS, COLS = np.arange(8, 22), np.arange(16, 336)
HOT = [124, 125, 126, 129, 130, 131, 256, 257, 258]
COLS = np.setdiff1d(COLS, HOT)
LMAX = 4.5e4
GB = [1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 28, 36, 46, 60, 78, 109]   # gain-index bins of g (gain 2 = index 1); 78-108 is g = 0
KG = len(GB) - 2
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def load(f):
    d = fits.getdata(f, 'SCI').astype(np.float64)                  # (10, 110, 32, 512)
    d -= np.median(d[:, :, 0:5], axis=2, keepdims=True)              # 1/f and reset level of each read, per column
    d = d[:, :, ROWS][..., COLS]                                     # (10, 110, nr, nc)
    dX = np.diff(d, axis=1)                                          # gains 2..110
    zero = d[:, 0] - np.median(dX[:, :4], axis=1)
    X = d - zero[:, None]
    return X


def clean(dX):
    """Mask gains more than 6 robust sigma from the pixel's running median (cosmic rays)."""
    from scipy.ndimage import median_filter
    m = median_filter(dX, size=(7, 1, 1), mode='nearest')
    r = dX - m
    s = 1.4826*np.median(np.abs(r), axis=0, keepdims=True)
    return np.abs(r) < 6*np.maximum(s, 3)


def G(a, N):
    v = N/SC
    return N*(1 + sum(c*v**(n + 1) for n, c in enumerate(a)))


def dG(a, N):
    v = N/SC
    return 1 + sum(c*(n + 2)*v**(n + 1) for n, c in enumerate(a))


def prep(Xs):
    """Stack integrations: gains dX (109, P), valid mask, read level (110, P)."""
    dXs, oks = [], []
    for X in Xs:
        dX = np.diff(X, axis=0)
        ok = clean(dX) & (np.cumprod(X[1:] < LMAX, axis=0) > 0)
        dXs.append(dX.reshape(len(dX), -1))
        oks.append(ok.reshape(len(ok), -1))
    dX, ok = np.concatenate(dXs, 1), np.concatenate(oks, 1)
    keep = (ok.sum(0) >= 20) & ((dX*ok).sum(0)/np.maximum(ok.sum(0), 1) > 20)
    return dX[:, keep], ok[:, keep]


def gvec(g, nk):
    """Extra fractional gain per gain index: 0 for gain 1 (index 0) and the last bin."""
    out = np.zeros(nk)
    for j in range(KG):
        out[GB[j]:GB[j + 1]] = g[j]
    return out


def fit(dX, ok, use_g, iters=10, chunk=8000):
    """Data dX_k = G(N_k) - G(N_(k-1)), N_k = F T_k, T_k = k + sum_(j<=k) g_j (time since reset, stretched by the
    time term); weights 1/F (Poisson). Alternate: (a, g) by weighted linear least squares at fixed F (normal
    equations in chunks of pixels); F per pixel by Gauss-Newton at fixed (a, g)."""
    nk, P = dX.shape
    k = np.arange(1, nk + 2, dtype=float)[:, None]             # reads 1..110
    F = (dX*ok).sum(0)/ok.sum(0)
    a, g = np.zeros(NC), np.zeros(KG)
    npar = NC + (KG if use_g else 0)
    for it in range(iters):
        T = k + np.r_[0, np.cumsum(gvec(g, nk))][:, None]
        AtA, Atb = np.zeros((npar, npar)), np.zeros(npar)
        for i0 in range(0, P, chunk):
            sl = slice(i0, i0 + chunk)
            Fc, okc = F[sl], ok[:, sl]
            N = Fc[None]*T
            cols = [np.diff(N*(N/SC)**(n + 1), axis=0) for n in range(NC)]
            if use_g:
                for j in range(KG):
                    Z = np.zeros((nk, len(Fc)))
                    Z[GB[j]:GB[j + 1]] = Fc
                    cols.append(Z)
            sw = np.sqrt(okc/np.maximum(Fc, 1)[None])
            M = np.stack(cols, -1)*sw[..., None]
            y = (dX[:, sl] - Fc[None])*sw
            M = M.reshape(-1, npar)
            AtA += M.T @ M
            Atb += M.T @ y.ravel()
        p = np.linalg.solve(AtA, Atb)
        a = p[:NC]
        if use_g:
            g = p[NC:]
        T = k + np.r_[0, np.cumsum(gvec(g, nk))][:, None]
        for _ in range(3):
            N = F[None]*T
            r = dX - np.diff(G(a, N), axis=0)
            J = np.diff(dG(a, N)*T, axis=0)
            F = F + (J*r*ok).sum(0)/(J*J*ok).sum(0)
    N = F[None]*T
    res = np.where(ok, (dX - np.diff(G(a, N), axis=0))/F[None], np.nan)
    err = np.sqrt(np.diag(np.linalg.inv(AtA)))
    return a, g, F, res, err


def Qinv(a, X):
    """Linearisation: N such that G(N) = X (Newton)."""
    N = np.array(X, float)
    for _ in range(30):
        N = N - (G(a, N) - X)/dG(a, N)
    return N


files = sorted(f for f in glob.glob('runs/prism_multi/brainstorm/lamp/*.fits') if fits.getheader(f)['LAMP'] == 'FLAT5')
data = {}
for f in files:
    ep = fits.getheader(f)['DATE-OBS'][:4]
    data[ep] = load(f)
    log(f'{ep}: {Path(f).name}, levels at the last read: median {np.median(data[ep][:, -1]):.0f}, '
        f'99th percentile {np.percentile(data[ep][:, -1], 99):.0f} DN')

fits_ = {}
WIN = [(1, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, 20), (20, 40), (40, 70), (70, 109)]
grid = np.array([5, 10, 20, 30, 40, 45])*1e3
oldQ = lambda X: X*(1 + sum(c*(X/SC)**(n + 1) for n, c in enumerate(E_OLD)))
log(f'\nold curve: Q(X)/X - 1 at {grid/1e3} kDN: ' + ' '.join(f'{(oldQ(x)/x - 1)*1e2:+.3f}%' for x in grid))
for name, sel, use_g in (('A int 1, no g', [0], False), ('B int 1, with g', [0], True),
                         ('C ints 2-10, with g', list(range(1, 10)), True), ('D ints 2-10, no g', list(range(1, 10)), False)):
    per = {}
    allr = []
    for ep, X in data.items():
        if len(sel) == 1:
            dX, ok = prep([X[i] for i in sel])
            per[ep] = fit(dX, ok, use_g)
    # all epochs together (subsample pixels of C/D to bound memory)
    dXs, oks = zip(*[prep([X[i] for i in sel]) for X in data.values()])
    dX, ok = np.concatenate(dXs, 1), np.concatenate(oks, 1)
    dX = dX.astype(np.float32)
    a, g, F, res, err = fit(dX, ok, use_g)
    fits_[name] = (a, g)
    log(f'\n{name}: {ok.sum()} gains in {ok.shape[1]} pixel ramps; a = {np.round(a, 4)}')
    log('  linearisation Q(X)/X - 1 at ' + ', '.join(f'{x/1e3:.0f}' for x in grid) + ' kDN: all ' +
        ' '.join(f'{(Qinv(a, x)/x - 1)*1e2:+.3f}%' for x in grid))
    for ep, pe in per.items():
        log(f'    {ep}: ' + ' '.join(f'{(Qinv(pe[0], x)/x - 1)*1e2:+.3f}%' for x in grid))
    log('  local response dX/dN = G\'(N) at the same N: ' + ' '.join(f'{(dG(a, x) - 1)*1e2:+.3f}%' for x in grid) +
        '   old: ' + ' '.join(f'{(1/((oldQ(Qinv(a, x) + 50) - oldQ(Qinv(a, x) - 50))/100) - 1)*1e2:+.3f}%' for x in grid))
    if use_g:
        log('  g (1e-4) by gain bins ' + ' '.join(f'{GB[j] + 1}-{GB[j + 1]}:{g[j]*1e4:+.0f}+-{err[NC + j]*1e4:.0f}' for j in range(KG))
            + f' (gains {GB[-2] + 1}-110: 0)')
        for ep, pe in per.items():
            log(f'    {ep}: ' + ' '.join(f'{x*1e4:+.0f}' for x in pe[1]))
    log('  residual gain (data - model)/F (1e-4), by gain windows ' + ' '.join(f'{a_ + 2}-{b + 1}' for a_, b in WIN))
    for lo, hi in ((20, 140), (140, 330), (330, 600)):
        sl = (F >= lo) & (F < hi)
        log(f'    rate {lo:3d}-{hi:3d} ({sl.sum():5d} px): ' + ' '.join(f'{np.nanmean(res[a_:b][:, sl])*1e4:+6.1f}' for a_, b in WIN))
np.savez(OUT/'lamp_curve_diff.npz', **{k.split()[0]: np.r_[v[0], v[1]] for k, v in fits_.items()}, nc=NC, sc=SC, gb=GB)
(OUT/'lamp_curve_diff.txt').write_text('\n'.join(lines) + '\n')
