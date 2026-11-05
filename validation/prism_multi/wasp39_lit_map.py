"""Map the column-level light curves of Rustamkulov et al. (2023; Zenodo 7388032) onto our columns and
integrations. All reductions share the raw data, so block-to-block noise in a column correlates with the
same column of ours. Output: runs/wasp39/juliet/lit_map.json. Run from validation/ with the folder that
holds normalized_specphot/ as argument.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import median_filter

base = Path(sys.argv[1])
r = np.load('runs/prism_multi/brainstorm/e1m_lt53.npz', allow_pickle=True)
flux, cols = r['flux'].astype(float), r['cols']
BLOCK = 20
nblocks = len(flux)
first_all = 1000 + BLOCK*np.arange(nblocks)
hp = lambda y: y - median_filter(y, size=(31, 1), mode='nearest')
ours = hp(flux/np.median(flux, axis=0))
ours = (ours - ours.mean(0))/ours.std(0)
out = {}
for n in ('Eureka', 'firefly', 'tshirt', 'Tiberius'):
    with h5py.File(base/f'normalized_specphot/{n}_normalized_specphot.h5', 'r') as f:
        a = f['specphot'][()]
    nc, nt = a.shape
    best_t = (-1, 0)
    for lag in ([0] if nt == 21500 else range(0, 21500 - nt + 1, 20)):
        fi = first_all - lag
        k = (fi >= 0) & (fi + BLOCK <= nt)
        th = np.stack([np.nanmean(a[:, f0:f0 + BLOCK], axis=1) for f0 in fi[k]])
        w = hp(np.nanmean(th[:, np.nanstd(th, axis=0) < np.nanpercentile(np.nanstd(th, axis=0), 50)], axis=1, keepdims=True))[:, 0]
        o = hp(np.mean(flux[k][:, (cols > 150) & (cols < 300)], axis=1, keepdims=True))[:, 0]
        c = np.corrcoef(w, o)[0, 1]
        if c > best_t[0]:
            best_t = (c, lag)
    lag = best_t[1]
    fi = first_all - lag
    k = (fi >= 0) & (fi + BLOCK <= nt)
    th = np.stack([np.nanmean(a[:, f0:f0 + BLOCK], axis=1) for f0 in fi[k]])
    th = hp(np.where(np.isfinite(th), th, np.nanmedian(th)))
    th = (th - th.mean(0))/np.maximum(th.std(0), 1e-12)
    cc = th.T @ ours[k]/k.sum()                 # (their column, our column index)
    peak = cc.max(1)
    j = cc.argmax(1)
    strong = peak > np.percentile(peak, 50)
    shift = cols[j] - np.arange(nc)
    vals, cnt = np.unique(shift[strong], return_counts=True)
    top = np.argsort(-cnt)[:4]
    s0 = int(vals[top[0]])
    # how sharp: correlation at the chosen shift against neighbours, median over columns
    def at(sh):
        idx = np.arange(nc) + sh
        g = np.isin(idx, cols)
        ii = np.searchsorted(cols, idx[g])
        return np.nanmedian(cc[np.nonzero(g)[0], ii])
    res = dict(lag=int(lag), shift=s0, r_time=float(best_t[0]), share=float(cnt[top[0]]/strong.sum()),
               r_at_shift={str(d): round(float(at(s0 + d)), 3) for d in (-2, -1, 0, 1, 2)},
               other_shifts={int(vals[t]): int(cnt[t]) for t in top})
    # the shift across the detector, to catch a mapping that is not one constant
    seg = {}
    for lo, hi in ((16, 100), (100, 180), (180, 260), (260, 336)):
        g = strong & (np.arange(nc) + s0 >= lo) & (np.arange(nc) + s0 < hi)
        if g.sum() > 3:
            v, c_ = np.unique(shift[g], return_counts=True)
            seg[f'{lo}-{hi}'] = (int(v[np.argmax(c_)]), round(float(np.median(peak[g])), 2))
    res['by_column'] = seg
    out[n] = res
    print(n, a.shape, res, flush=True)
json.dump(out, open('runs/wasp39/juliet/lit_map.json', 'w'), indent=1)
