"""Per-pixel zero-point offset b of the recorded ramps, measured outside the model, per visit and per family.

Recorded counts are raw minus the CRDS superbias (chosen by date) minus the background-row median of the
column, so a pixel keeps b = (its bias on the day) - (superbias) - (column background), the same in every
group. Measured where a pixel is faint: the lamp curve linearises X - b, a straight line through groups
2.. (group 1 left out, it carries the first-group deficit) with X below XMAX gives the intercept, iterated
on b. Visits are grouped by the correlation of their maps; family maps are medians over members; the
superbias differences (0476 - 0299, 0546 - 0476) are tested as predictors; the maps are compared with the
offsets pixel_phys.py fitted for a held-out visit (fit_offset: own value for faint pixels, row-parity mean
for the rest).
  python prism_multi/pixel_offset_map.py <phys tag of a held-out fit>   (from validation/)
Output: runs/prism_multi/pixel/offset_map.npz and .txt, prism_multi/doc/pixel/offset_map.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else 't1k1w'
OUT = Path('runs/prism_multi/pixel')
REFS = Path.home()/'crds_cache/references/jwst/nirspec'
XMAX = 6e3                         # DN, highest recorded value used for the intercept (checked at 12e3)
SKIP = ('wasp39in', 'wasp39first200')
LAMP = C.own_curve('lamp')

V = {}
for n in ('medians.npz', 'medians_extra.npz', 'medians_new.npz'):
    z = np.load(OUT/n)
    rows, cols = z['rows'], z['cols']
    for k in z.files:
        if z[k].ndim == 3 and k not in SKIP:
            V[k] = z[k].astype(float)
NR, NC = len(rows), len(cols)
HOT = np.zeros((NR, NC), bool)
for rr, cc in C.HOT:
    if rr in rows and cc in cols:
        HOT[list(rows).index(rr), list(cols).index(cc)] = True


def intercept(X, xmax):
    """b per pixel (NaN where fewer than 2 groups after the first are below xmax)."""
    ng = X.shape[0]
    g = np.arange(1, ng + 1, dtype=float)[:, None, None]
    use = (X < xmax) & (g > 1)
    use &= np.minimum.accumulate(use[::-1] | (g == 1), axis=0)[::-1] | ~use   # no gaps: stop at first bright
    n = use.sum(0)
    b = np.zeros((NR, NC))
    for _ in range(4):
        Y = LAMP(np.maximum(X - b, 0.))
        w = use.astype(float)
        gm = (w*g).sum(0)/np.maximum(n, 1)
        ym = (w*Y).sum(0)/np.maximum(n, 1)
        sl = (w*(g - gm)*(Y - ym)).sum(0)/np.maximum((w*(g - gm)**2).sum(0), 1e-9)
        b = b + (ym - sl*gm)            # linearised intercept ~ recorded intercept near zero counts
    ok = (n >= 2) & ~HOT & (X[1] > 50)  # some light, so the line is defined
    return np.where(ok, b, np.nan)


B = {k: intercept(X, XMAX) for k, X in V.items()}
B12 = {k: intercept(X, 12e3) for k, X in V.items()}
names = list(V)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 50 else np.nan


def rsd(a):
    a = a[np.isfinite(a)]
    return 1.4826*np.median(np.abs(a - np.median(a)))


R = np.array([[corr(B[a], B[b]) for b in names] for a in names])
# families: average linkage, merge while the mean correlation between two groups exceeds 0.7
groups = [[k] for k in names]
while True:
    best, pair = 0.7, None
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            r_ = np.nanmean([R[names.index(a), names.index(b)] for a in groups[i] for b in groups[j]])
            if r_ > best:
                best, pair = r_, (i, j)
    if pair is None:
        break
    groups[pair[0]] += groups.pop(pair[1])
fam = {k: f for f, g_ in enumerate(groups) for k in g_}
sb = {k: fits.getdata(REFS/f'jwst_nirspec_superbias_{k}.fits', 'SCI').astype(float)[np.ix_(rows, cols)]
      for k in ('0299', '0476', '0546')}
D1, D2 = sb['0476'] - sb['0299'], sb['0546'] - sb['0476']
D1, D2 = D1 - np.nanmedian(D1, 0), D2 - np.nanmedian(D2, 0)   # column-common part goes into the background

lines = [f'zero-point offset b per visit (intercept of groups 2.. below {XMAX/1e3:.0f} kDN, lamp-linearised)',
         f'{"visit":15s} {"family":>6s} {"pixels":>7s} {"median":>7s} {"scatter":>8s} {"odd-even":>9s} '
         f'{"r(6k,12k)":>9s} {"r 0476-0299":>12s} {"r 0546-0476":>12s}']
ODD = (rows % 2 == 1)[:, None]
for k in names:
    b = B[k]
    oe = np.nanmedian(np.where(ODD, b, np.nan)) - np.nanmedian(np.where(~ODD, b, np.nan))
    lines.append(f'{k:15s} {fam[k]:6d} {np.isfinite(b).sum():7d} {np.nanmedian(b):7.1f} {rsd(b):8.1f} {oe:9.1f} '
                 f'{corr(b, B12[k]):9.2f} {corr(b, D1):12.2f} {corr(b, D2):12.2f}')
lines.append('\ncorrelation between visits (pixels faint in both):')
lines.append(' '*15 + ' '.join(f'{k[:6]:>6s}' for k in names))
for a in names:
    lines.append(f'{a:15s} ' + ' '.join(f'{R[names.index(a), names.index(b)]:6.2f}' for b in names))

FM, FS, FN = {}, {}, {}
lines.append('\nfamily maps (median over members; spread = robust scatter of member minus map):')
for f in sorted(set(fam.values())):
    mem = [k for k in names if fam[k] == f]
    st = np.stack([B[k] for k in mem])
    FM[f] = np.nanmedian(st, 0)
    FN[f] = np.isfinite(st).sum(0)
    FS[f] = rsd((st - FM[f]).ravel()) if len(mem) > 1 else np.nan
    core = (rows >= 14) & (rows <= 16)
    lines.append(f'  family {f}: {", ".join(mem)}; pixels covered {np.isfinite(FM[f]).mean():.2f} '
                 f'(core rows 14-16, cols 90-170: {np.isfinite(FM[f][np.ix_(core, (cols >= 90) & (cols < 170))]).mean():.2f}); '
                 f'member scatter about the map {FS[f]:.1f} DN; map scatter {rsd(FM[f]):.1f} DN')

# comparison with the offsets the model fitted for the held-out visit
zt = np.load(OUT/f'phys_{TAG}.npz')
vt = str(zt['test'])
tc = list(zt['cols'])
jj = [list(cols).index(c) for c in tc]
fitted = zt['test_off']
Xt = zt['test_recorded']
faint = Xt[0] < 5e3
ft = fam[vt]
others = [k for k in names if fam[k] == ft and k != vt]
loo = np.nanmedian(np.stack([B[k] for k in others]), 0)[:, jj] if others else np.full(fitted.shape, np.nan)
own = B[vt][:, jj]
lines.append(f'\nheld-out {vt} (family {ft}), offsets fitted by phys_{TAG} against the measurements:')
for lab, ref in (('own intercepts of this visit', own), (f'map of the other family members ({", ".join(others)})', loo)):
    for sl, nm in ((faint, 'faint pixels (own fitted offset)'), (~faint, 'brighter pixels (row-parity mean)')):
        m = sl & np.isfinite(ref)
        if m.sum() > 10:
            d = fitted[m] - ref[m]
            lines.append(f'  {lab}, {nm}: {m.sum()} pixels, r {np.corrcoef(fitted[m], ref[m])[0, 1]:+.2f}, '
                         f'fitted - measured median {np.median(d):+.1f}, scatter {rsd(d):.1f} DN, |d| > 30 DN: {(np.abs(d) > 30).sum()}')
m = np.isfinite(loo) & np.isfinite(own)
if m.sum() > 10:
    lines.append(f'  own intercepts against the other members\' map: r {np.corrcoef(own[m], loo[m])[0, 1]:+.2f}, '
                 f'scatter {rsd(own[m] - loo[m]):.1f} DN ({m.sum()} pixels)')
txt = '\n'.join(lines)
print(txt)
(OUT/'offset_map.txt').write_text(txt + '\n')
np.savez(OUT/'offset_map.npz', rows=rows, cols=cols, names=names, visit_b=np.stack([B[k] for k in names]),
         family=np.array([fam[k] for k in names]), family_map=np.stack([FM[f] for f in sorted(FM)]),
         family_n=np.stack([FN[f] for f in sorted(FN)]), xmax=XMAX)

# ---------------------------------------------------------------- plot
fams = sorted(FM)
fig = plt.figure(figsize=(13, 3.0 + 1.9*len(fams) + 4.2))
gs = fig.add_gridspec(len(fams) + 1, 2, height_ratios=[1]*len(fams) + [2.3], hspace=0.55, wspace=0.25)
ext = [cols[0] - 0.5, cols[-1] + 0.5, rows[-1] + 0.5, rows[0] - 0.5]
for i, f in enumerate(fams):
    a = fig.add_subplot(gs[i, :])
    im = a.imshow(FM[f], aspect='auto', cmap='RdBu_r', vmin=-40, vmax=40, extent=ext, interpolation='nearest')
    mem = [k for k in names if fam[k] == f]
    a.set_title(f'family {f}: {", ".join(mem)}', fontsize=9, loc='left')
    a.set_ylabel('row')
    if i == len(fams) - 1:
        a.set_xlabel('column')
    fig.colorbar(im, ax=a, pad=0.01, label='b (DN)')
a = fig.add_subplot(gs[-1, 0])
im = a.imshow(R, cmap='viridis', vmin=0, vmax=1)
a.set_xticks(range(len(names)), [k[:8] for k in names], rotation=90, fontsize=7)
a.set_yticks(range(len(names)), [f'{k[:10]} ({fam[k]})' for k in names], fontsize=7)
a.set_title('correlation of b between visits', fontsize=10, loc='left')
fig.colorbar(im, ax=a, pad=0.01)
a = fig.add_subplot(gs[-1, 1])
for sl, c, nm in ((faint, '#0072B2', 'faint: own fitted offset'), (~faint, '#D55E00', 'brighter: row-parity mean')):
    m = sl & np.isfinite(loo)
    a.plot(loo[m], fitted[m], '.', ms=3, color=c, alpha=0.6, label=nm)
lim = [-60, 60]
a.plot(lim, lim, color='0.4', lw=0.8)
a.set_xlim(lim)
a.set_ylim(lim)
a.set_xlabel('b from the other members of the family (DN)')
a.set_ylabel(f'offset fitted by phys_{TAG} (DN)')
a.set_title(f'{vt}: fitted against measured elsewhere', fontsize=10, loc='left')
a.legend(frameon=False, fontsize=8)
for ax_ in fig.axes:
    if hasattr(ax_, 'spines'):
        ax_.spines[['top', 'right']].set_visible(False)
o = Path('prism_multi/doc/pixel/offset_map.png')
fig.savefig(o, dpi=110, bbox_inches='tight')
print('saved', o)
