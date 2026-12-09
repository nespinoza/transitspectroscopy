"""Does the bend of a ramp depend on the neighbours' counts (extended lamp against point-source star)?

After the lamp linearisation f(X) = X + X h(X), the column sums of the stars still gain ~0.2% more per group
(pair test). Hypothesis: a fraction eta of a pixel's bend follows its neighbours' counts instead of its own,
  Q = X + h(X) [(1 - eta) X + eta KX]   (KX: mean of the neighbours),
which is the lamp curve when all pixels fill together (KX = X). Then a linearised sum over a column is too
high by eta C, with C = sum h(X) (X - KX), and each gain by eta dC. A plain error of the curve's strength
(level only) gives a dA instead, A = sum X h(X). Three populations, same statistic (gains of the linearised
sum over rows, divided by their mean, each sum's mean removed; pooled regression on dA, dB = dA - dC):
- star column sums (rows 11-19), groups >= 2, while the brightest pixel is below CUT;
- lamp sums across each slit edge (lit rows next to dark ones, slow ramps: contrast without the rate);
- lamp interior (no contrast; must be straight), and, there, columns of different rate at the same counts.
  python prism_multi/contrast_bend_test.py   (from validation/)
Output: runs/prism_multi/full/contrast_bend_test.txt
"""
import glob
from pathlib import Path

import numpy as np

D = Path('runs/prism_multi/full')
E = np.load('runs/prism_multi/brainstorm/lamp_own_curve.npy')
SC_L = 6e4
HOT = [125, 130, 257]
VIS = ['trappist1_1331o001', 'trappist1_1331o002', 'trappist1_1331o003', 'trappist1_1331o104',
       'trappist1_9256o013', 'wasp39']
rng = np.random.default_rng(1)
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def h(X):
    u = X/SC_L
    return sum(c*u**(n + 1) for n, c in enumerate(E))


def sums(X, rows, kern):
    """X (reads, 32, 512) counts above reset. Linearised sum S and the predictors A, B over the rows."""
    Kv = np.full_like(X, np.nan)
    Kv[:, 1:-1] = (X[:, :-2] + X[:, 2:])/2
    if kern == 'v':
        K = Kv
    else:
        Kh = np.full_like(X, np.nan)
        Kh[:, :, 1:-1] = (X[:, :, :-2] + X[:, :, 2:])/2
        K = (Kv + Kh)/2
    hh = h(X)
    return ((X + X*hh)[:, rows].sum(1), (X*hh)[:, rows].sum(1), (K*hh)[:, rows].sum(1), X[:, rows].max(1))


def regress(S, A, B, pk, cut, first, label, fmin=5e3):
    """Gains from read `first` on (0-based gain index), valid while pk < cut; sums with >= 3 gains and a mean gain
    above fmin. In DN (bright sums weigh more), each sum's mean and a constant per gain index removed."""
    dS, dA, dB = (np.diff(q, axis=0, prepend=0)[first:] for q in (S, A, B))
    ok = pk[first:] < cut
    ok &= np.cumprod(ok, axis=0).astype(bool)
    cols = ok.sum(0) >= 3
    ok = ok[:, cols]
    w = ok/np.maximum(ok.sum(0), 1)
    F = (dS[:, cols]*w).sum(0)
    c2 = F > fmin
    ok, w, F = ok[:, c2], w[:, c2], F[c2]
    y, xa, xb = (q[:, cols][:, c2] for q in (dS, dA, dB))
    y, xa, xb = (np.where(ok, q - (q*w).sum(0), 0) for q in (y, xa, xb))
    nk, nc = y.shape
    kidx = np.repeat(np.arange(nk), nc).reshape(nk, nc)

    def fit(ix):
        m = ok[:, ix].ravel()
        Y, XA, XB = y[:, ix].ravel()[m], xa[:, ix].ravel()[m], xb[:, ix].ravel()[m]
        Dm = (kidx[:, ix].ravel()[m][:, None] == np.arange(1, nk)[None]).astype(float)   # constant per gain index
        out, rr = [], [np.sqrt(np.mean(Y**2))]
        for M in ([XA], [XA - XB], [XA, XB]):
            M = np.column_stack(M + [Dm])
            c = np.linalg.lstsq(M, Y, rcond=None)[0]
            out += list(c[:M.shape[1] - Dm.shape[1]])
            rr.append(np.sqrt(np.mean((Y - M @ c)**2)))
        c = np.linalg.lstsq(Dm, Y, rcond=None)[0]
        rr.insert(1, np.sqrt(np.mean((Y - Dm @ c)**2)))
        return np.r_[out, rr, np.corrcoef(XA, XB)[0, 1]]
    full = fit(np.arange(nc))
    bs = np.array([fit(rng.integers(0, nc, nc)) for _ in range(200)])
    e = bs.std(0)
    tr = [np.sum(np.where(ok[k] & ok[0], y[k] - y[0], 0))/np.sum(np.where(ok[k] & ok[0], F, 0)) for k in range(1, min(nk, 4))]
    log(f'  {label:34s} {nc:4d} sums: level-only a {full[0]:+.3f}+-{e[0]:.3f}; neighbours eta {full[1]:+.3f}+-{e[1]:.3f}; '
        f'both: a {full[2]:+.3f}+-{e[2]:.3f} b {full[3]:+.3f}+-{e[3]:.3f}; rms DN: raw {full[4]:.1f}, consts '
        f'{full[5]:.1f}, a {full[6]:.1f}, eta {full[7]:.1f}, both {full[8]:.1f}; corr {full[9]:.3f}; '
        f'gain change from the first, 1e-4 of the gain: ' + ' '.join(f'{t*1e4:+.0f}' for t in tr))
    return full, e


TR = np.arange(11, 20)
log('STARS: column sums rows 11-19, groups 2 on (out of transit means)')
star = {}
for LAB in VIS:
    z = np.load(D/f'reset_rows_{LAB}.npz')
    oot = (z['p'] == 0) & z['goodb']
    acc, n, i0 = 0, 0, 0
    for f in sorted(glob.glob(str(D/f'full_{LAB}_*-seg*.npz'))):
        q = np.load(f)
        m = oot[i0:i0 + len(q['blk'])]
        i0 += len(m)
        acc = acc + (q['blk'][m] - q['bgblk'][m][:, :, None, :]).sum(0, dtype=float)
        n += m.sum()
    X = acc/n
    X[:, :, [c + d for c in HOT for d in (-1, 0, 1)]] = np.nan
    log(LAB)
    for kern in ('v', '4'):
        for cut in (3e4, 2e4):
            S, A, B, pk = sums(X, TR, kern)
            good = np.isfinite(S).all(0) & np.isfinite(B).all(0)
            star[LAB, kern, cut] = regress(S[:, good], A[:, good], B[:, good], pk[:, good], cut, 1,
                                           f'kernel {kern}, below {cut/1e3:.0f} kDN')
    S, A, B, pk = sums(X, np.arange(8, 24), 'v')
    good = np.isfinite(S).all(0) & np.isfinite(B).all(0)
    regress(S[:, good], A[:, good], B[:, good], pk[:, good], 3e4, 1, 'kernel v, rows 8-23, below 30')

log('\nLAMPS (FLAT5, 110 groups, reads every 10 groups; counts above the line through groups 1-4 at group 0)')
lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
g = np.arange(1, 5.)
lamp = {}
for ep in ('2024', '2025', '2026'):
    d = lm[ep].astype(float)
    d = d - np.median(d[:, 0:5], axis=1, keepdims=True)
    sl = ((g - g.mean())[:, None, None]*d[:4]).sum(0)/((g - g.mean())**2).sum()
    d = d - (d[:4].mean(0) - sl*g.mean())
    X = d[9::10]                                               # groups 10, 20, ..., 110
    X[:, :, :100] = np.nan
    X[:, :, 331:] = np.nan
    X[:, :, [c + dd for c in HOT for dd in (-1, 0, 1)]] = np.nan
    log(ep)
    for kern in ('v', '4'):
        for name, rows in (('low edge rows 4-10', np.arange(4, 11)), ('high edge rows 20-26', np.arange(20, 27)),
                           ('interior rows 11-19', TR)):
            for cut in (3e4, 4.6e4):
                S, A, B, pk = sums(X, rows, kern)
                good = np.isfinite(S).all(0) & np.isfinite(B).all(0)
                lamp[ep, kern, name, cut] = regress(S[:, good], A[:, good], B[:, good], pk[:, good], cut, 0,
                                                    f'{name}, kernel {kern}, below {cut/1e3:.0f}')
    # rate against counts in the interior: gain of the linearised interior sum (per pixel), relative to its value at
    # 2-5 kDN, in bins of counts, for columns of different rate
    Xi = d[4::5][:, TR]                                        # every 5 groups
    Si = (Xi + Xi*h(Xi)).mean(1)
    Gi = np.diff(Si, axis=0)
    Ci = (Xi.mean(1)[1:] + Xi.mean(1)[:-1])/2
    rate = Gi[:3].mean(0)/5
    edges = np.array([2, 5, 8, 11, 14, 17, 20, 25, 30, 36, 42])*1e3
    okc = np.zeros(512, bool)
    okc[100:331] = True
    okc[[c + dd for c in HOT for dd in (-1, 0, 1)]] = False
    log('  interior, linearised gain relative to 2-5 kDN (1e-4), by counts bin (kDN) ' +
        ' '.join(f'{a/1e3:.0f}-{b/1e3:.0f}' for a, b in zip(edges[1:-1], edges[2:])))
    for lo, hi in ((60, 140), (140, 220), (220, 330), (330, 420), (420, 520)):
        cs = np.where(okc & (rate >= lo) & (rate < hi))[0]
        if len(cs) < 5:
            continue
        ref = np.array([np.mean(Gi[(Ci[:, c] >= edges[0]) & (Ci[:, c] < edges[1]), c]) for c in cs])
        row = []
        for a, b in zip(edges[1:-1], edges[2:]):
            v = np.array([np.mean(Gi[(Ci[:, c] >= a) & (Ci[:, c] < b), c])/r - 1 if
                          ((Ci[:, c] >= a) & (Ci[:, c] < b)).any() else np.nan for c, r in zip(cs, ref)])
            fin = np.isfinite(v)
            row.append(f'{np.mean(v[fin])*1e4:+5.0f}+-{np.std(v[fin])/np.sqrt(fin.sum())*1e4:2.0f}' if fin.sum() > 4
                       else '    --  ')
        log(f'    rate {lo:3d}-{hi:3d} DN/group ({len(cs):3d} cols): ' + ' '.join(row))
(D/'contrast_bend_test.txt').write_text('\n'.join(lines) + '\n')
