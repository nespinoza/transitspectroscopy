"""Zero-point offset b of every pixel from the in-flight lamp ramps (FLAT5, 110 groups, uniform light).

Uniform light pushes no charge between pixels, so the intercept of a lamp ramp is the bias of the day,
core pixels included. The raw lamp medians (lamp_meds.npz, 2024-08, 2025-08, 2026-08) are reduced as the
science ramps are (prism_reduce_means.py): minus a superbias, minus the median of the background rows
(0-4, 27-31) per column and group; b is the intercept of the lamp-linearised groups 2.. below XMAX.
Each superbias (0299, 0476, 0546) is tried. The result is checked on the science visits where the
intercept is clean, rows away from the trace (<= 11, >= 19; offset_map.npz), and then compared with the
offsets the model fitted for the held-out visit.
  python prism_multi/pixel_offset_lamp.py [phys tag]   (from validation/; after pixel_offset_map.py)
Output: runs/prism_multi/pixel/offset_lamp.npz and .txt, prism_multi/doc/pixel/offset_lamp.png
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
XMAX = 6e3
BG = np.r_[0:5, 27:32]
LAMP = C.own_curve('lamp')
SBS = ('0299', '0476', '0546')

om = np.load(OUT/'offset_map.npz')
rows, cols, names = om['rows'], om['cols'], list(om['names'])
Bsci, fam = om['visit_b'], om['family']
lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
EPOCHS = ('2024', '2025', '2026')
sb = {k: fits.getdata(REFS/f'jwst_nirspec_superbias_{k}.fits', 'SCI').astype(float) for k in SBS}


def intercept(X):
    """b per pixel from groups 2.. below XMAX, lamp-linearised, iterated on b (as pixel_offset_map.py)."""
    ng = X.shape[0]
    g = np.arange(1, ng + 1, dtype=float)[:, None, None]
    use = (X < XMAX) & (g > 1)
    use &= np.cumprod(use | (g == 1), axis=0).astype(bool)          # contiguous from group 2
    n = use.sum(0)
    w = use.astype(float)
    b = np.zeros(X.shape[1:])
    for _ in range(4):
        Y = LAMP(np.maximum(X - b, 0.))
        gm = (w*g).sum(0)/np.maximum(n, 1)
        ym = (w*Y).sum(0)/np.maximum(n, 1)
        sl = (w*(g - gm)*(Y - ym)).sum(0)/np.maximum((w*(g - gm)**2).sum(0), 1e-9)
        b = b + (ym - sl*gm)
    return np.where(n >= 5, b, np.nan)


L = {}
for e in EPOCHS:
    raw = lm[e].astype(float)                                          # (110, 32, 512)
    for s in SBS:
        d = raw - sb[s][None]
        d = d - np.median(d[:, BG], axis=1, keepdims=True)
        L[e, s] = intercept(d[:, rows][:, :, cols])
rate = np.median(np.diff(lm['2025'].astype(float)[:12], axis=0), 0)[np.ix_(rows, cols)]


def rsd(a):
    a = a[np.isfinite(a)]
    return 1.4826*np.median(np.abs(a - np.median(a)))


def cmp(a, b, m):
    m = m & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan, np.nan, np.nan, 0
    return np.corrcoef(a[m], b[m])[0, 1], np.median(a[m] - b[m]), rsd(a[m] - b[m]), int(m.sum())


CLEAN = np.broadcast_to(((rows <= 11) | (rows >= 19))[:, None], (len(rows), len(cols)))
lines = ['lamp intercepts (bias of the day minus superbias, background rows removed per column)',
         f'lamp rate (2025, early groups): median {np.median(rate):.0f} DN/group over rows {rows[0]}-{rows[-1]}; '
         f'groups below {XMAX/1e3:.0f} kDN used: ~{int(XMAX/np.median(rate))}',
         '\nlamp epochs against each other (superbias 0476 for both), all pixels of rows 8-23:']
for a, b in (('2024', '2025'), ('2025', '2026'), ('2024', '2026')):
    r, md, sc, n = cmp(L[a, '0476'], L[b, '0476'], np.ones_like(CLEAN))
    lines.append(f'  {a} vs {b}: r {r:.2f}, median diff {md:+.1f}, scatter {sc:.1f} DN ({n} px)')
lines.append('\nscience visits, clean pixels (rows <= 11 or >= 19): b against the lamp prediction; best match marked')
lines.append(f'{"visit":15s} {"fam":>3s} ' + ' '.join(f'{e + "/" + s:>17s}' for e in EPOCHS for s in SBS))
best = {}
for i, k in enumerate(names):
    res = {(e, s): cmp(Bsci[i], L[e, s], CLEAN) for e in EPOCHS for s in SBS}
    bb = min(res, key=lambda q: res[q][2] if np.isfinite(res[q][2]) else 1e9)
    best[k] = bb
    lines.append(f'{k:15s} {fam[i]:3d} ' + ' '.join(
        f'{"*" if q == bb else " "}r{res[q][0]:+.2f} s{res[q][2]:5.1f}{"" if True else ""}'.rjust(17) for q in res))
lines.append('  (r: correlation, s: robust scatter of science minus lamp, DN)')

# held-out visit: lamp prediction against what the model used
zt = np.load(OUT/f'phys_{TAG}.npz')
vt = str(zt['test'])
jj = [list(cols).index(c) for c in zt['cols']]
e_, s_ = best[vt]
iv = names.index(vt)
shift = np.nanmedian((Bsci[iv] - L[e_, s_])[CLEAN])                    # visit level against the lamp epoch
pred = (L[e_, s_] + shift)[:, jj]
fitted, Xt = zt['test_off'], zt['test_recorded']
faint = Xt[0] < 5e3
core = np.isin(zt['rows'], [13, 14, 15, 16, 17])[:, None] & np.ones_like(faint)
lines.append(f'\nheld-out {vt}: lamp {e_} with superbias {s_}, plus the visit level {shift:+.1f} DN (median over clean pixels)')
for nm, m in (('faint pixels, away from the trace', faint & ~core), ('faint pixels in rows 13-17', faint & core),
              ('brighter pixels (row-parity mean used)', ~faint)):
    r, md, sc, n = cmp(fitted, pred, m)
    lines.append(f'  {nm:40s}: {n:4d} px; fitted - lamp: median {md:+6.1f}, scatter {sc:5.1f} DN, r {r:+.2f}; '
                 f'|diff| > 30 DN: {int((np.abs(fitted - pred)[m & np.isfinite(pred)] > 30).sum())}')
i15 = list(zt['rows']).index(15)
lines.append('  core row 15, lamp b along the columns (DN), every 12th column from 90: ' + ' '.join(
    f'{c}:{pred[i15, j]:+.0f}' for j, c in enumerate(zt['cols']) if c >= 90 and (c - 90) % 12 == 0 and c < 340))
txt = '\n'.join(lines)
print(txt)
(OUT/'offset_lamp.txt').write_text(txt + '\n')
np.savez(OUT/'offset_lamp.npz', rows=rows, cols=cols, epochs=EPOCHS, superbias=SBS,
         lamp_b=np.stack([[L[e, s] for s in SBS] for e in EPOCHS]), best_visit=np.array([f'{k}:{best[k][0]}/{best[k][1]}' for k in names]),
         test=vt, test_pred=pred, test_fitted=fitted)

# ---------------------------------------------------------------- plot
fig = plt.figure(figsize=(13, 10))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.6], hspace=0.5, wspace=0.25)
ext = [cols[0] - 0.5, cols[-1] + 0.5, rows[-1] + 0.5, rows[0] - 0.5]
for q, (img, ttl) in enumerate(((L[e_, s_], f'lamp {e_}, superbias {s_}: b of every pixel'),
                               (Bsci[iv], f'{vt}: ramp intercepts (rows 13-17 carry the sharing curvature)'))):
    a = fig.add_subplot(gs[q, :])
    im = a.imshow(img, aspect='auto', cmap='RdBu_r', vmin=-40, vmax=40, extent=ext, interpolation='nearest')
    a.set_title(ttl, fontsize=10, loc='left')
    a.set_ylabel('row')
    fig.colorbar(im, ax=a, pad=0.01, label='b (DN)')
a.set_xlabel('column')
a = fig.add_subplot(gs[2, 0])
m = CLEAN & np.isfinite(Bsci[iv]) & np.isfinite(L[e_, s_])
a.plot(L[e_, s_][m] + shift, Bsci[iv][m], '.', ms=3, color='#0072B2', alpha=0.5)
a.plot([-80, 80], [-80, 80], color='0.4', lw=0.8)
a.set_xlim(-80, 80)
a.set_ylim(-80, 80)
a.set_xlabel('b from the lamp (DN)')
a.set_ylabel(f'b from {vt} intercepts (DN)')
a.set_title('check on clean pixels (rows <= 11, >= 19)', fontsize=10, loc='left')
a = fig.add_subplot(gs[2, 1])
for r, c in ((13, '#009E73'), (14, '#56B4E9'), (15, '#0072B2'), (16, '#E69F00'), (17, '#D55E00')):
    i = list(zt['rows']).index(r)
    a.plot(zt['cols'], pred[i], '-', color=c, lw=1.2, label=f'row {r}, lamp')
a.plot(zt['cols'], fitted[i15], 'k.', ms=3, label='row 15, used by the model')
a.axhline(0, color='0.6', lw=0.8)
a.set_xlabel('column')
a.set_ylabel('b (DN)')
a.set_title(f'{vt}: lamp b in the trace rows, and what the model used', fontsize=10, loc='left')
a.legend(frameon=False, fontsize=7, ncol=2)
for ax_ in fig.axes:
    ax_.spines[['top', 'right']].set_visible(False)
o = Path('prism_multi/doc/pixel/offset_lamp.png')
fig.savefig(o, dpi=110, bbox_inches='tight')
print('saved', o)
