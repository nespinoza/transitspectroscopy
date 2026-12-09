"""Covariance of group differences in the data: Poisson + read noise, and the -sigma^2 between neighbours.

For one integration, D_k = G_k - G_{k-1}: V[D_k] = lambda/g + 2 s^2 (DN^2), Cov[D_k, D_{k+1}] = -s^2, 0 beyond (read
noise s per read, gain g e/DN). The block products average n integrations, so both scale by 1/n. Slow changes
(transit, drifts) are removed with differences of consecutive blocks: d_b = D_b - D_{b+1}, V[d]/2 and
Cov[d_k, d_k+1]/2. Per pixel, then pooled in bins of the pixel's rate; fit n V = F/g + 2 s^2, n C1 = -s^2.
  python prism_multi/gdiff_noise.py   (from validation/)
Output: runs/prism_multi/diff/gdiff_noise.txt
"""
import glob
from pathlib import Path

import numpy as np

OUT = Path('runs/prism_multi/diff')
RW = np.arange(4, 28)
SETS = {'wasp39': 'runs/prism_multi/full/full_wasp39_*-seg00[12].npz',
        'trappist1_1331o001': 'runs/prism_multi/full/full_trappist1_1331o001_*-seg*.npz',
        'kepler51': 'runs/prism_multi/frame/frame_kepler51_*-seg00[12].npz',
        'teegarden': 'runs/prism_multi/frame/frame_teegarden_*-seg00[12].npz'}
FB = np.array([0, 5, 20, 50, 150, 500, 1500, 5000, 15000, 40000])
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


log('per exposure, pooled by rate F (DN/group): n V[D_k], n Cov[D_k, D_k+1], n Cov[D_k, D_k+2] (DN^2), n = integrations '
    'per block after clipping; prediction V = F/g + 2 s^2, C1 = -s^2, C2 = 0')
for v, pat in SETS.items():
    Ds, ns = [], []
    for f in sorted(glob.glob(pat)):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, RW]
        Ds.append(np.diff(R, axis=1))                                   # (nb, ng-1, nr, nc)
        ns.append(int(z['block']) - z['nrej'][:, RW].astype(float))     # (nb, nr, nc)
        del R
    rows = []
    for D, n in zip(Ds, ns):
        d = D[1:] - D[:-1]                                              # consecutive blocks
        neff = 2/(1/n[1:] + 1/n[:-1])                                   # harmonic mean
        rows.append((d, neff))
    d = np.concatenate([r[0] for r in rows])
    neff = np.concatenate([r[1] for r in rows])
    good = np.abs(d) < 8*1.4826*np.median(np.abs(d), axis=0, keepdims=True) + 1e-9
    good = good.all(1, keepdims=True)                                   # whole ramp clean in that block pair
    w = good.astype(float)
    nb = w.sum(0)[0]
    F = np.median(np.concatenate(Ds), axis=0).mean(0)                   # (nr, nc) rate
    nmean = (neff[:, None]*w).sum(0)[0]/np.maximum(nb, 1)
    V = ((d**2)*w).sum(0)/np.maximum(nb, 1)/2*nmean                     # (ng-1, nr, nc)
    C1 = ((d[:, :-1]*d[:, 1:])*w).sum(0)/np.maximum(nb, 1)/2*nmean
    C2 = ((d[:, :-2]*d[:, 2:])*w).sum(0)/np.maximum(nb, 1)/2*nmean if d.shape[1] > 2 else None
    ng1 = d.shape[1]
    log(f'\n{v}: {ng1} group differences, {d.shape[0]} block pairs, n ~ {np.median(nmean):.0f}')
    Fp, Vp, C1p = [], [], []
    for a, b in zip(FB[:-1], FB[1:]):
        m = (F >= a) & (F < b) & (nb > 10)
        m[:, :8] = m[:, -8:] = False
        if m.sum() < 20:
            continue
        vv = np.median(V[:, m].mean(0))
        c1 = np.median(C1[:, m].mean(0))
        c2 = np.median(C2[:, m].mean(0)) if C2 is not None else np.nan
        fm = np.median(F[m])
        Fp.append(fm); Vp.append(vv); C1p.append(c1)
        log(f'  F {a:6.0f}-{b:<6.0f} (median {fm:8.1f}, {m.sum():5d} px): V {vv:9.1f}  C1 {c1:+8.1f}  C2 {c2:+7.1f}'
            f'   C1/V {c1/vv:+.3f}')
    Fp, Vp, C1p = map(np.array, (Fp, Vp, C1p))
    A = np.stack([Fp, np.ones_like(Fp)], 1)
    wt = 1/np.maximum(Vp, 1)
    p = np.linalg.lstsq(A*wt[:, None], Vp*wt, rcond=None)[0]
    log(f'  fit V = F/g + 2 s^2: g = {1/p[0]:.3f} e/DN, s = {np.sqrt(max(p[1], 0)/2):.1f} DN;'
        f'  -C1 at the faintest bin {-C1p[0]:.1f} DN^2 (s^2 from V: {p[1]/2:.1f})')
(OUT/'gdiff_noise.txt').write_text('\n'.join(lines) + '\n')
