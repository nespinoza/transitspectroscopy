"""Star-only response curve from column-box sums, and the per-group transit-depth test.

1. Curve. Median ramp per pixel per visit (blocks of 20 integrations, the first 3 blocks of the exposure left
   out), bad pixels replaced along the row, box sums over 3 columns x rows 4-27; one curve Q(X) = X (1 + h(X))
   for all six visits such that every box's linearised gains are flat (box_conservation.py's method).
2. Test. Per block, the linearised gain k (2-5) summed over the boxes whose pixels stay below LFILL through read
   5, in two classes of peak level (< 10 kDN, 10-38 kDN). Each gain's light curve is fitted with a + b t + D_k s(t),
   where s(t) is the transit shape of the mean of the four gains (smoothed, unit depth). With a level-only curve
   that is right, the gains see the same light: D_k equal. Reported: D_k / mean(D) - 1 in ppm of depth and
   the depth difference D_k - mean(D) in ppm of flux. Also without linearisation (the test's power).
  python prism_multi/box_transit_test.py   (from validation/)
Output: runs/prism_multi/diff/box_transit_test.txt, .npz; prism_multi/doc/box_conservation/transit_test.png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.ndimage import median_filter                                # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
SC, NC, LFILL, W, SKIP = 6e4, 3, 38e3, 3, 3
RW = np.arange(4, 28)
HOT = [124, 125, 126, 129, 130, 131, 256, 257, 258]
VISITS = ['trappist1_1331o001', 'trappist1_1331o002', 'trappist1_1331o003', 'trappist1_1331o104',
          'trappist1_9256o013', 'wasp39']
CLS = [(0, 10e3), (10e3, LFILL)]
GRID = np.array([2, 5, 10, 20, 30, 38])*1e3
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def levels(R):
    """R (..., 5, nr, 512) -> levels X_k = R_k - R_1 + (R_2 - R_1)."""
    return R - R[..., :1, :, :] + (R[..., 1:2, :, :] - R[..., :1, :, :])


def bad_mask(X):
    g = X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    return bad


def fix(X, bad):
    Xn = np.median(np.stack([np.roll(X, s, axis=-1) for s in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad, Xn, X)


def box_cols(lo, hi):
    out = []
    for a, b in [(lo, 123), (132, 255), (259, hi)]:
        for c0 in range(a, b + 1 - W + 1, W):
            out.append(np.arange(c0, c0 + W))
    return np.array(out)


def Q(c, X):
    return X*(1 + sum(cn*(X/SC)**(n + 1) for n, cn in enumerate(c)))


# ---------------------------------------------------------------------------------------------- 1. curve
med, info = {}, {}
for v in VISITS:
    meds, nbs = [], []
    for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, RW]
        if i == 0:
            R = R[SKIP:]
        meds.append(np.median(R, axis=0))
        nbs.append(len(R))
    X = levels(np.average(meds, axis=0, weights=nbs))
    bad = bad_mask(X)
    X = fix(X, bad[None])
    colsum = (X[1] - X[0]).sum(0)
    lit = np.where(colsum > 300)[0]
    bc = box_cols(max(lit.min(), 16), min(lit.max(), 500))
    med[v] = X
    info[v] = (bad, bc)
    log(f'{v}: {bad.sum()} bad pixels, {len(bc)} boxes')

AtA, Atb = np.zeros((NC, NC)), np.zeros(NC)
for v in VISITS:
    X = med[v]
    bad, bc = info[v]
    T = np.stack([X] + [X*(X/SC)**(n + 1) for n in range(NC)]).sum(2)        # (1+NC, 5, 512) column sums
    S = T[..., bc].sum(-1)                                                    # (1+NC, 5, B)
    mx = X.max(1)[..., bc].max(-1)                                            # (5, B)
    dS = np.diff(S, axis=1)
    ok = np.cumprod(mx[1:] < LFILL, axis=0).astype(bool)
    keep = (ok.sum(0) >= 2) & (dS[0, 0] > 20)
    dS, ok = dS[..., keep], ok[:, keep]
    nk = ok.sum(0)
    F = (dS[0]*ok).sum(0)/nk
    dm = lambda a: np.where(ok, a - (a*ok).sum(0)/nk, 0)                     # noqa: E731
    w = np.sqrt(ok/F[None])
    A = np.stack([dm(dS[1 + n]) for n in range(NC)], -1)*w[..., None]
    y = -dm(dS[0])*w
    A = A.reshape(-1, NC)
    AtA += A.T @ A
    Atb += A.T @ y.ravel()
C = np.linalg.solve(AtA, Atb)
log(f'\ncurve (3-column boxes, six visits, first {SKIP} blocks out): c = {np.round(C, 5)}')
log('  Q(X)/X - 1 at ' + ', '.join(f'{x/1e3:.0f}' for x in GRID) + ' kDN: ' +
    ' '.join(f'{(Q(C, x)/x - 1)*1e2:+.3f}%' for x in GRID))

# ---------------------------------------------------------------------------------------------- 2. test
def transit_flags(t, wl):
    s = median_filter(wl, 9, mode='nearest')
    n = len(t)
    e = np.r_[0:int(0.15*n), int(0.85*n):n]
    s = s/np.polyval(np.polyfit(t[e], s[e], 1), t)
    depth = 1 - np.percentile(s, 2)
    intr = s < 1 - 0.5*depth
    # keep the largest contiguous run
    idx = np.where(intr)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
    best = max(runs, key=len)
    flag = np.zeros(n, bool)
    flag[best[0]:best[-1] + 1] = True
    return flag


def fit_depths(t, L, shape, use):
    """L (nb, 4): fit each gain with a + b t + D s; return D (fractional), errors (scaled by sqrt chi2)."""
    A = np.stack([np.ones_like(t), t - t.mean(), shape], -1)[use]
    D, E = [], []
    for k in range(L.shape[1]):
        y = L[use, k]
        p, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ p
        cov = np.linalg.inv(A.T @ A)*np.var(r)*len(y)/(len(y) - 3)
        D.append(-p[2]/p[0])
        E.append(np.sqrt(cov[2, 2])/p[0])
    return np.array(D), np.array(E)


summary = {}
for v in VISITS:
    bad, bc = info[v]
    X0 = med[v]
    mx0 = X0.max(1)[..., bc].max(-1)
    allok = mx0[-1] < LFILL                                                   # boxes below LFILL at read 5
    pk = mx0[-1]
    Ls = {'lin': [], 'raw': []}
    tt = []
    for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, RW]
        sl = slice(SKIP, None) if i == 0 else slice(None)
        X = fix(levels(R[sl]), bad[None, None])
        del R
        for name, cc in (('lin', C), ('raw', np.zeros(NC))):
            Qc = Q(cc, X).sum(2)                                              # (nb, 5, 512)
            dQ = np.diff(Qc[..., bc].sum(-1), axis=1)                         # (nb, 4, B)
            Ls[name].append(np.stack([dQ[..., allok & (pk >= a) & (pk < b)].sum(-1) for a, b in CLS], 1))
        tt.append(z['mid_time'][sl])
        del X
    t = (np.concatenate(tt) - np.concatenate(tt)[0])*24
    out = {}
    for name in Ls:
        L = np.concatenate(Ls[name])                                          # (nb, ncls, 4)
        out[name] = L
    wl = out['lin'].sum((1, 2))
    intr = transit_flags(t, wl)
    log(f'\n{v}: {len(t)} blocks, in transit {intr.sum()} ({t[intr].min():.2f}-{t[intr].max():.2f} h); boxes '
        + ', '.join(f'{(allok & (pk >= a) & (pk < b)).sum()} peaking {a/1e3:.0f}-{b/1e3:.0f} kDN' for a, b in CLS))
    for j, (a, b) in enumerate(CLS):
        for name in ('lin', 'raw'):
            L = out[name][:, j]                                               # (nb, 4)
            m = L.mean(1)
            # shape from the mean of the gains: smoothed, baseline-normalised, unit depth
            s = median_filter(m, 7, mode='nearest')
            base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
            shape = 1 - s/base
            shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
            shape /= np.median(shape[intr])
            D, E = fit_depths(t, L, shape, np.ones(len(t), bool))
            Dm = np.average(D, weights=1/E**2)
            summary[(v, j, name)] = (D, E, Dm)
            log(f'  peak {a/1e3:.0f}-{b/1e3:.0f} kDN, {name:3s}: depth {Dm*1e6:7.0f} ppm; D_k - mean (ppm) '
                + ' '.join(f'{(d - Dm)*1e6:+6.0f}+-{e*1e6:3.0f}' for d, e in zip(D, E))
                + '   relative ' + ' '.join(f'{(d/Dm - 1)*1e2:+.2f}%' for d in D))

log('\n=== all visits: D_k - mean (ppm), weighted mean over the five TRAPPIST-1 visits (relative to depth, %)')
for j, (a, b) in enumerate(CLS):
    for name in ('lin', 'raw'):
        rel = np.array([summary[(v, j, name)][0]/summary[(v, j, name)][2] - 1 for v in VISITS[:5]])
        er = np.array([summary[(v, j, name)][1]/summary[(v, j, name)][2] for v in VISITS[:5]])
        mu = (rel/er**2).sum(0)/(1/er**2).sum(0)
        se = 1/np.sqrt((1/er**2).sum(0))
        chi = (((rel - mu)/er)**2).sum()
        log(f'  peak {a/1e3:.0f}-{b/1e3:.0f} kDN {name}: ' + ' '.join(f'{m*1e2:+.2f}+-{s*1e2:.2f}%' for m, s in zip(mu, se))
            + f'   (chi2 of the visits about the mean {chi:.1f} for {rel.size - 4} dof)')
        rw = summary[('wasp39', j, name)]
        log(f'     WASP-39: ' + ' '.join(f'{(d/rw[2] - 1)*1e2:+.2f}+-{e/rw[2]*1e2:.2f}%' for d, e in zip(rw[0], rw[1])))
np.savez(OUT/'box_transit_test.npz', c=C, nc=NC, sc=SC)
(OUT/'box_transit_test.txt').write_text('\n'.join(lines) + '\n')

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for j, a_ in enumerate(ax):
    for i, v in enumerate(VISITS):
        for name, mk, off in (('lin', 'o', -0.06), ('raw', 'x', 0.06)):
            D, E, Dm = summary[(v, j, name)]
            a_.errorbar(np.arange(2, 6) + off + 0.02*(i - 2.5), (D/Dm - 1)*1e2, E/Dm*1e2, fmt=mk, ms=4,
                        color=plt.cm.tab10(i), label=(v if name == 'lin' else None) if j == 0 else None,
                        mfc='none' if name == 'raw' else None, lw=0.8)
    a_.axhline(0, color='0.6', lw=0.6)
    a_.set_xticks([2, 3, 4, 5])
    a_.set_xlabel('gain')
    a_.set_title(f'boxes peaking {CLS[j][0]/1e3:.0f}-{CLS[j][1]/1e3:.0f} kDN (o: star curve, x: none)', loc='left')
ax[0].set_ylabel('depth_k / mean depth - 1 (%)')
ax[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig(DOC/'transit_test.png', dpi=150)
