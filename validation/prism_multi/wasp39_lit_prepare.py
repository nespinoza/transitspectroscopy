"""Published PRISM light curves on the same footing as ours, for wasp39_juliet.py: same blocks of 20
integrations, same first 1000 integrations skipped, and, for Rustamkulov et al. (2023), the same columns in
the same 0.04 um bins with the same flux weights. Formal errors are not published for those, so the
point-to-point scatter of each bin is used; the jitter stays free as for ours. No slope factor. Carter et al.
(2024) channels are wider than 0.04 um at 1-2 um and are kept as published, with their errors.
Run from validation/: python prism_multi/wasp39_lit_prepare.py <folder with x/ and carter_prism_lc.h5>
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

base = Path(sys.argv[1])
OUT = Path('runs/wasp39/juliet')
T0 = json.load(open(OUT/'white_prism.json'))['t0']
BLOCK = 20
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
del ramps
keep = first >= 1000
first, times = first[keep], times[keep]
t_all = times + (2400000.5 if times[0] < 2.4e6 else 0.)
z = np.load(OUT/'lc_prism.npz')
wl, col_flux, ours_cols = z['wl'], z['col_flux'], z['cols']
LO, HI = z['lo'], z['hi']


def blocks(a, fi):
    """Clipped mean per block: (columns, ints) to (blocks, columns), as in prism_reduce_means.py."""
    out = np.full((len(fi), a.shape[0]), np.nan)
    for b, f0 in enumerate(fi):
        x = a[:, f0:f0 + BLOCK]
        with np.errstate(all='ignore'):
            med = np.nanmedian(x, axis=1, keepdims=True)
            mad = 1.4826*np.nanmedian(np.abs(x - med), axis=1, keepdims=True)
            x = np.where(np.abs(x - med) < 5*np.maximum(mad, 1e-6), x, np.nan)
            out[b] = np.nanmean(x, axis=1)
    return out


def p2p(y):
    d = np.diff(y)
    return 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2)


def norm(t, f):
    return f/np.nanmedian(f[np.abs(t - T0) > 0.09])


def exact_lag(a, approx):
    """Integration offset of a trimmed series, from the same noise in the white light."""
    r = np.load('runs/prism_multi/brainstorm/e1m_lt53.npz', allow_pickle=True)
    o = r['flux'].astype(float)[:, (r['cols'] > 150) & (r['cols'] < 300)].mean(1)
    o = o - median_filter(o, 31, mode='nearest')
    g = np.nanstd(a[:, :2000], axis=1)
    w_int = np.nanmean(a[(g < np.nanpercentile(g, 50))], axis=0)
    best = []
    for lag in range(approx - 25, approx + 26):
        fi = first - lag
        k = (fi >= 0) & (fi + BLOCK <= a.shape[1])
        w = np.array([w_int[f0:f0 + BLOCK].mean() for f0 in fi[k]])
        w = w - median_filter(w, 31, mode='nearest')
        best.append((np.corrcoef(w, o[k])[0, 1], lag))
    best.sort(reverse=True)
    return best[0][1], best[:3]


MAP = json.load(open(OUT/'lit_map.json'))
for name, nm in (('Eureka', 'eureka'), ('firefly', 'firefly'), ('tshirt', 'tshirt'), ('Tiberius', 'tiberius')):
    with h5py.File(base/f'x/normalized_specphot/{name}_normalized_specphot.h5', 'r') as f:
        a = f['specphot'][()]
    shift, lag = MAP[name]['shift'], MAP[name]['lag']
    if a.shape[1] != 21500:
        lag, top = exact_lag(a, lag)
        print(f'{name}: exact lag {lag}; top correlations {[(round(c, 3), l) for c, l in top]}')
    fi = first - lag
    k = (fi >= 0) & (fi + BLOCK <= a.shape[1])
    B = blocks(a, fi[k])
    t = t_all[k]
    del a
    # column j of ours is column j - shift of theirs
    idx = ours_cols - shift
    have = (idx >= 0) & (idx < B.shape[1])
    Fcol = np.full((len(t), len(ours_cols)), np.nan)
    Fcol[:, have] = B[:, idx[have]]
    good = np.all(np.isfinite(Fcol), axis=0) & np.isfinite(wl) & (col_flux > 0)
    F, E, cen, lo_, hi_, nc = [], [], [], [], [], []
    for lo, hi in zip(LO, HI):
        m = good & (wl >= lo) & (wl < hi)
        full = (np.isfinite(wl) & (wl >= lo) & (wl < hi)).sum()
        if not m.any():
            continue
        y = norm(t, (Fcol[:, m]*col_flux[m]).sum(1)/col_flux[m].sum())
        F.append(y), E.append(p2p(y)), cen.append(0.5*(lo + hi)), lo_.append(lo), hi_.append(hi), nc.append(f'{m.sum()}/{full}')
    m = good & (wl > 0.6) & (wl < 5.3)
    white = norm(t, (Fcol[:, m]*col_flux[m]).sum(1)/col_flux[m].sum())
    np.savez(OUT/f'lc_{nm}.npz', t=t, flux=np.array(F), err=np.array(E), centres=cen, white=white, white_err=p2p(white),
             lo=np.array(lo_), hi=np.array(hi_), kappa=np.ones(len(cen)), ncol=np.array(nc))
    print(f'{name}: {len(t)} blocks, {len(cen)} bins, columns used {good.sum()}/{np.isfinite(wl).sum()}, partial bins {sum(a_.split("/")[0] != a_.split("/")[1] for a_ in nc)}, median error {1e6*np.median(E):.0f}, white {1e6*p2p(white):.0f} ppm', flush=True)
with h5py.File(base/'carter_prism_lc.h5', 'r') as h:
    data, err, mask, w, wlo, whi = h['data'][()], h['err'][()], h['mask'][()], h['wavelength'][()], h['wave_low'][()], h['wave_hi'][()]
data = np.where(mask != 0, np.nan, data)
sel = (w > 0.6) & (w < 4.36)
B = blocks(data, first)
ok = np.isfinite(B).all(0)
print('Carter channels with gaps', (~ok).sum(), 'of', len(ok), 'near', np.round(w[~ok][:5], 2))
B = np.where(np.isfinite(B), B, np.nan)
F, E, cen, lo_, hi_ = [], [], [], [], []
for j in np.nonzero(sel & (np.isfinite(B).mean(0) > 0.99))[0]:
    y = B[:, j]
    y = np.where(np.isfinite(y), y, np.nanmedian(y))
    y_n = norm(t_all, y)
    F.append(y_n), E.append(np.nanmedian(err[j])/np.nanmedian(data[j])/np.sqrt(BLOCK))
    cen.append(w[j]), lo_.append(wlo[j]), hi_.append(whi[j])
wsel = (w > 0.6) & (w < 5.3) & (np.isfinite(B).mean(0) > 0.99)
white = norm(t_all, np.nansum(B[:, wsel], axis=1))
np.savez(OUT/'lc_carter.npz', t=t_all, flux=np.array(F), err=np.array(E), centres=cen, white=white, white_err=p2p(white),
         lo=np.array(lo_), hi=np.array(hi_), kappa=np.ones(len(cen)))
print(f'Carter: {len(t_all)} blocks, {len(cen)} channels, median formal error {1e6*np.median(E):.0f}, median p2p {1e6*np.median([p2p(y) for y in F]):.0f} ppm')
