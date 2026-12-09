"""Zero-point offset b of every pixel from SUB512 darks, checked against the science visits.

A dark has no light, so after the same reduction as the science ramps (minus the superbias the visit was
reduced with, chosen by date as CRDS does; minus the background-row median per column and group) its
level is b directly, core pixels included. Science ramps see only groups 1-6 after a reset, so the dark
b is taken the same way: the intercept of a line through groups 2-5. The drift of b with time since
reset (groups 1-20 against the mean of the later groups) is reported. Each dark is compared with each
science visit on clean pixels (rows <= 11 or >= 19, intercepts from offset_map.npz).
  python prism_multi/pixel_offset_dark.py [phys tag]   (from validation/; after dark_fetch_reduce.py)
Output: runs/prism_multi/pixel/offset_dark.npz and .txt, prism_multi/doc/pixel/offset_dark.png
"""

import sys
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else 't1k1w'
OUT = Path('runs/prism_multi/pixel')
REFS = Path.home()/'crds_cache/references/jwst/nirspec'
BG = np.r_[0:5, 27:32]
DATES = {'trappist1a': '2023-06-28', 'trappist1b': '2023-10-28', 'trappist1c': '2023-06-22',
         'trappist1d': '2023-07-23', 'hats72': '2025-06-16', 'kepler51': '2023-05-29', 'ph2a': '2024-09-10',
         'toi3714': '2024-02-29', 'wasp39': '2022-07-10', 'lp791': '2023-06-17', 'toi3984': '2024-04-28',
         'toi4010': '2024-11-14', 'toi4010b': '2025-08-07', 'toi4010c': '2024-10-05', 'wasp103': '2025-07-06',
         'wasp19b': '2023-02-18', 'wasp6': '2025-10-16', 'wasp19a': '2025-03-22', 'trappist1new': '2026-06-06'}
sbf = {k: fits.getdata(REFS/f'jwst_nirspec_superbias_{k}.fits', 'SCI').astype(float) for k in ('0299', '0476', '0546')}


def superbias_of(d):
    """The SUB512 superbias CRDS picks for a date (use-after 2022-01-01, 2024-06-05, 2025-11-22)."""
    return '0546' if d >= '2025-11-22' else '0476' if d >= '2024-06-05' else '0299'


om = np.load(OUT/'offset_map.npz')
rows, cols, names, Bsci, fam = om['rows'], om['cols'], list(om['names']), om['visit_b'], om['family']
CLEAN = np.broadcast_to(((rows <= 11) | (rows >= 19))[:, None], (len(rows), len(cols)))
darks = sorted(Path('runs/prism_multi/darks').glob('dark_*.npz'), key=lambda p: str(np.load(p)['date']))
D = [(p.stem[5:], np.load(p)) for p in darks]


def reduce_(raw, sbk):
    """raw (groups, 32, 512) -> as the science reduction, cropped to the medians' rows and columns."""
    d = raw - sbf[sbk][None]
    d = d - np.median(d[:, BG], axis=1, keepdims=True)
    return d[:, rows][:, :, cols]


def b_of(raw, sbk):
    e = reduce_(raw['early'], sbk)
    g = np.arange(2, 6, dtype=float)
    y = e[1:5]
    sl = ((g - g.mean())[:, None, None]*(y - y.mean(0))).sum(0)/((g - g.mean())**2).sum()
    return y.mean(0) - sl*g.mean(), e, reduce_(raw['late'][None], sbk)[0]


def rsd(a):
    a = a[np.isfinite(a)]
    return 1.4826*np.median(np.abs(a - np.median(a)))


def cmp(a, b, m):
    m = m & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan, np.nan, np.nan
    return np.corrcoef(a[m], b[m])[0, 1], np.median(a[m] - b[m]), rsd(a[m] - b[m])


ALL = np.ones_like(CLEAN)
lines = ['SUB512 NRS1 darks (NRSRAPID): b = intercept of groups 2-5, reduced as the science ramps']
lines.append(f'{"dark":27s} {"date":10s} {"groups":>6s} {"ints":>4s}  b(2-5) vs b(later groups): '
             f'{"r":>5s} {"median":>7s} {"scatter":>7s}   group-to-group level, median over pixels (DN), groups 1..8')
B0 = {}
for k, z in D:
    b, e, late = b_of(z, '0476')
    B0[k] = b
    r, md, sc = cmp(b, late, ALL)
    prof = np.median(e[:8] - late[None], axis=(1, 2))
    lines.append(f'{k:27s} {str(z["date"]):10s} {int(z["ngroups"]):6d} {int(z["nints"]):4d}  {"":26s}'
                 f'{r:5.2f} {md:+7.1f} {sc:7.1f}   ' + ' '.join(f'{v:+5.1f}' for v in prof))
lines.append('\ndark against dark (superbias 0476 for both), all pixels of the rows kept:')
ks = list(B0)
for a, b in zip(ks[:-1], ks[1:]):
    r, md, sc = cmp(B0[a], B0[b], ALL)
    lines.append(f'  {a} ({str(dict(D)[a]["date"])}) vs {b} ({str(dict(D)[b]["date"])}): r {r:.2f}, '
                 f'median diff {md:+.1f}, scatter {sc:.1f} DN')

lines.append('\nscience visits, clean pixels: science b against each dark reduced with the visit\'s superbias '
             '(r / scatter DN); * nearest dark in time')
lines.append(f'{"visit":13s} {"date":10s} {"sb":4s} ' + ' '.join(f'{str(z["date"])[2:7]:>11s}' for _, z in D))
best = {}
for i, v in enumerate(names):
    dv, sbk = DATES[v], superbias_of(DATES[v])
    near = int(np.argmin([abs((date.fromisoformat(str(z['date'])) - date.fromisoformat(dv)).days) for _, z in D]))
    cells, res = [], []
    for j, (k, z) in enumerate(D):
        r, md, sc = cmp(Bsci[i], b_of(z, sbk)[0], CLEAN)
        res.append((sc, j, md))
        cells.append(f'{"*" if j == near else " "}{r:+.2f}/{sc:4.1f}')
    best[v] = (near, min(res)[1])
    lines.append(f'{v:13s} {dv} {sbk} ' + ' '.join(f'{c:>11s}' for c in cells))
lines.append('  (for reference: the same pixels repeat between visits of one family to ~5 DN, and the '
             'lamp gave r 0.1-0.4 / 25-30 DN)')

zt = np.load(OUT/f'phys_{TAG}.npz')
vt = str(zt['test'])
iv = names.index(vt)
j = best[vt][0]
k, z = D[j]
bd = b_of(z, superbias_of(DATES[vt]))[0]
shift = np.nanmedian((Bsci[iv] - bd)[CLEAN])
jj = [list(cols).index(c) for c in zt['cols']]
pred = (bd + shift)[:, jj]
fitted, Xt = zt['test_off'], zt['test_recorded']
faint = Xt[0] < 5e3
trace = np.isin(zt['rows'], [13, 14, 15, 16, 17])[:, None] & np.ones_like(faint)
lines.append(f'\nheld-out {vt}: nearest dark {k} ({str(z["date"])}), visit level {shift:+.1f} DN')
for nm, m in (('faint, away from the trace', faint & ~trace), ('faint, rows 13-17', faint & trace),
              ('brighter (row-parity mean used)', ~faint)):
    r, md, sc = cmp(fitted, pred, m)
    lines.append(f'  {nm:32s}: fitted - dark median {md:+6.1f}, scatter {sc:5.1f} DN, r {r:+.2f} ({int(m.sum())} px)')
txt = '\n'.join(lines)
print(txt)
(OUT/'offset_dark.txt').write_text(txt + '\n')
np.savez(OUT/'offset_dark.npz', rows=rows, cols=cols, darks=[k for k, _ in D],
         dates=[str(z['date']) for _, z in D], b_0476=np.stack([B0[k] for k in ks]), test=vt, test_pred=pred)

# ---------------------------------------------------------------- plot
fig, ax = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw=dict(hspace=0.4, wspace=0.25))
a = ax[0, 0]
for k_, z_ in D:
    e = reduce_(z_['early'], '0476')
    late = reduce_(z_['late'][None], '0476')[0]
    a.plot(np.arange(1, 21), np.median(e - late[None], axis=(1, 2)), '-o', ms=3, lw=1,
           label=f'{str(z_["date"])}')
a.axhline(0, color='0.6', lw=0.8)
a.set_xlabel('group after reset')
a.set_ylabel('level - level of the later groups (DN)')
a.set_title('Dark level against time since reset, median over pixels', fontsize=10, loc='left')
a.legend(frameon=False, fontsize=6, ncol=2)
a = ax[0, 1]
m = CLEAN & np.isfinite(Bsci[iv])
a.plot(bd[m] + shift, Bsci[iv][m], '.', ms=3, color='#0072B2', alpha=0.5)
a.plot([-80, 80], [-80, 80], color='0.4', lw=0.8)
a.set_xlim(-80, 80)
a.set_ylim(-80, 80)
a.set_xlabel(f'b from dark {str(z["date"])} (DN)')
a.set_ylabel(f'b from {vt} intercepts (DN)')
a.set_title('check on clean pixels (rows <= 11, >= 19)', fontsize=10, loc='left')
a = ax[1, 0]
im = a.imshow(bd + shift, aspect='auto', cmap='RdBu_r', vmin=-40, vmax=40, interpolation='nearest',
              extent=[cols[0] - 0.5, cols[-1] + 0.5, rows[-1] + 0.5, rows[0] - 0.5])
a.set_title(f'b from the dark, {vt} superbias and level', fontsize=10, loc='left')
a.set_xlabel('column')
a.set_ylabel('row')
fig.colorbar(im, ax=a, pad=0.01, label='DN')
a = ax[1, 1]
i15 = list(zt['rows']).index(15)
for r, c in ((14, '#56B4E9'), (15, '#0072B2'), (16, '#E69F00')):
    a.plot(zt['cols'], pred[list(zt['rows']).index(r)], '-', color=c, lw=1.2, label=f'row {r}, dark')
a.plot(zt['cols'], fitted[i15], 'k.', ms=3, label='row 15, used by the model')
a.axhline(0, color='0.6', lw=0.8)
a.set_xlabel('column')
a.set_ylabel('b (DN)')
a.set_title(f'{vt}: dark b in the core rows, and what the model used', fontsize=10, loc='left')
a.legend(frameon=False, fontsize=7)
for a in ax.ravel():
    a.spines[['top', 'right']].set_visible(False)
o = Path('prism_multi/doc/pixel/offset_dark.png')
fig.savefig(o, dpi=110, bbox_inches='tight')
print('saved', o)
