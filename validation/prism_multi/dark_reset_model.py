"""Bias levels in the SUB512 darks: how far off is the superbias, and can the reset level of the trace rows be
predicted from the columns the science exposures leave unlit?

In a dark the recorded group 1 is pure bias (plus dark current, negligible), so the true level of every pixel is
known. Each dark is reduced as the science (CRDS superbias, then the median of the background rows 0-4, 27-31
per column, group and integration); O = group 1 is then the offset the science would carry in its group-1 gain.
The first integration of each dark is dropped (no reset history).

1. How far off (static): per dark, the mean O over integrations in the trace rows (11-19) of the columns that
   carry light in the science (75-323): per-pixel error (noise removed), odd-even row parity, mean trace column
   sum, and the scatter of the column sums once the mean is removed (what a per-visit row-parity level, as D1
   uses for bright pixels, leaves).
2. In time, within a dark: the trace column sum averaged over the lit columns, Tbar(int), against the row offset
   of rows 11-19 estimated from unlit columns only (median per row): the 71 columns the saved science ramps have
   (16-74, 324-335), or every unlit column of the subarray (0-74, 324-511). Pooled over darks, rms before and
   after, with the white-noise expectation from the per-pixel noise.
3. Over hours: darks of one day referred to the day's mean map; per-dark means of the same quantities, scatter
   across the day against the noise expectation. Also the per-pixel and per-column static change within a day.
4. The 2022 dark (100 integrations x 30 groups, 7 s cadence): the same in blocks of 1-33 integrations.
  python prism_multi/dark_reset_model.py         (from validation/; after dark_fetch_ints.py)
Output: runs/prism_multi/darks/dark_reset_model.txt, prism_multi/doc/pixel/dark_reset_model.png
"""

import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

D = Path('runs/prism_multi/darks')
DOC = Path('prism_multi/doc/pixel')
SBDIR = Path(os.environ.get('CRDS_PATH', str(Path.home()/'crds_cache')))/'references/jwst/nirspec'
TR, BG = np.r_[11:20], np.r_[0:5, 27:32]
ODD = TR % 2 == 1
LIT = np.r_[75:324]                     # columns with light in rows 11-19 (TRAPPIST-1, saved range 16-335)
F71 = np.r_[16:75, 324:336]             # unlit columns of the saved science range
FALL = np.r_[0:75, 324:512]             # every unlit column of the subarray (if beyond 335 is unlit)
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def rvar(a):
    a = np.asarray(a, float).ravel()
    return (1.4826*np.median(np.abs(a - np.median(a))))**2


def clipmean(T, axis):
    med = np.median(T, axis, keepdims=True)
    mad = 1.4826*np.median(np.abs(T - med), axis, keepdims=True)
    m = np.abs(T - med) < 5*np.maximum(mad, 1e-6)
    return np.sum(np.where(m, T, 0.), axis)/np.sum(m, axis)


def series(O):
    """Per integration: Tbar (lit columns), and the trace sum of the row offsets from unlit columns."""
    Tbar = clipmean(O[:, TR][:, :, LIT].sum(1), 1)
    b71 = np.median(O[:, :, F71], 2)[:, TR].sum(1)
    ball = np.median(O[:, :, FALL], 2)[:, TR].sum(1)
    return Tbar, b71, ball


SBC = {}
rec = []
for f in sorted(glob.glob(str(D/'ints_*.npz'))):
    z = np.load(f)
    if z['raw'].shape[0] < 4:
        continue
    name = str(z['superbias'])
    if name not in SBC:
        SBC[name] = fits.getdata(SBDIR/name, 'SCI').astype(np.float32)
    X = z['raw'][:, :2].astype(np.float32) - SBC[name]
    X -= np.median(X[:, :, BG], axis=2, keepdims=True)
    O = X[1:, 0]
    n = len(O)
    Obar = O.mean(0)
    sig = 1.4826*np.median(np.abs(O - Obar))*np.sqrt(n/(n - 1))     # per-pixel white noise of one group 1
    # noise of one trace column sum (the background median is shared by the 9 rows of a column, so not 3 sig)
    Tc = O[:, TR].sum(1)
    sigT = 1.4826*np.median(np.abs(Tc - Tc.mean(0)))*np.sqrt(n/(n - 1))
    # noise of the trace sum of row offsets from unlit columns: two interleaved halves, var(A - B)/4 for the full set
    Op = O - Obar
    vb = {}
    for nm, Fc in (('c71', F71), ('call', FALL)):
        dA = np.median(Op[:, :, Fc[0::2]], 2)[:, TR].sum(1) - np.median(Op[:, :, Fc[1::2]], 2)[:, TR].sum(1)
        vb[nm] = np.var(dA, ddof=1)/4                                   # var(A - B) = 2 var(half) = 4 var(full)
    rec.append(dict(fs=Path(f).stem[5:], prog=str(z['program']), date=str(z['date']), mjd=float(z['expstart']),
                    O=O, n=n, Obar=Obar, sig=sig, sigT=sigT, vb=vb, sb=name.split('_')[-1][:4],
                    t=(np.asarray(z['int_start'][1:], float) - float(z['expstart']))*24))

# ---------------------------------------------------------------- 1. static
log('1. How far off the superbias is (CRDS choice), trace rows 11-19 of the lit columns 75-323, after the')
log('   background-row subtraction. Per pixel: true scatter (noise removed); parity: odd minus even rows; S1: mean')
log('   trace column sum; col scatter: true scatter of the column sums about their mean (DN per column).')
log(f"{'file-set':27s} {'date':10s} sb   n  noise/px noise/col px-rms  parity    S1   col-scatter")
for r in rec:
    P = r['Obar'][TR][:, LIT]
    nv = r['sig']**2/r['n']
    pr = np.sqrt(max(rvar(P) - nv, 0))
    par = P[ODD].mean() - P[~ODD].mean()
    res = P - np.where(ODD[:, None], P[ODD].mean(), P[~ODD].mean())
    cs = res.sum(0)
    csc = np.sqrt(max(rvar(cs) - r['sigT']**2/r['n'], 0))
    r.update(pxrms=pr, par=par, S1=P.sum(0).mean(), csc=csc)
    log(f"{r['fs']:27s} {r['date']} {r['sb']} {r['n']:3d}  {r['sig']:6.1f}  {r['sigT']:6.1f}  {pr:6.1f}  {par:+6.1f}  "
        f"{r['S1']:+6.1f}  {csc:6.1f}")
log(f"  median over darks: noise per pixel {np.median([r['sig'] for r in rec]):.1f} DN, true per-pixel error "
    f"{np.median([r['pxrms'] for r in rec]):.1f} DN, |parity| {np.median([abs(r['par']) for r in rec]):.1f} DN, "
    f"|S1| {np.median([abs(r['S1']) for r in rec]):.1f} DN/col, column scatter {np.median([r['csc'] for r in rec]):.1f} DN/col")

# ---------------------------------------------------------------- 2. within a dark
log('\n2. Within a dark (each dark referred to its own mean): trace column sum averaged over the lit columns, Tbar,')
log('   before and after subtracting the row offsets (rows 11-19) measured in unlit columns; pooled rms per')
log('   integration (DN per column) and the white-noise expectation from the per-pixel noise.')
acc = {k: [0., 0] for k in ('raw', 'c71', 'call')}
exp = {k: [] for k in acc}
for r in rec:
    Tb, b71, ball = series(r['O'] - r['Obar'])
    r['ser'] = (Tb, b71, ball)
    for k, v in (('raw', Tb), ('c71', Tb - b71), ('call', Tb - ball)):
        acc[k][0] += np.sum((v - v.mean())**2)
        acc[k][1] += len(v) - 1
    st = r['sigT']/np.sqrt(len(LIT))
    exp['raw'].append(st)
    exp['c71'].append(np.sqrt(st**2 + r['vb']['c71']))
    exp['call'].append(np.sqrt(st**2 + r['vb']['call']))
for k, lab in (('raw', 'no correction'), ('c71', 'row offsets from the 71 unlit science columns'),
               ('call', 'row offsets from all 263 unlit columns')):
    log(f'   {lab:46s}: rms {np.sqrt(acc[k][0]/acc[k][1]):5.1f}, white expectation {np.median(exp[k]):4.1f} DN/col')
noglitch = [r for r in rec if not r['fs'].startswith('jw01130')]
for k in ('raw', 'c71', 'call'):
    ss = sum(np.sum((v - v.mean())**2) for v in [{'raw': r['ser'][0], 'c71': r['ser'][0] - r['ser'][1],
                                                  'call': r['ser'][0] - r['ser'][2]}[k] for r in noglitch])
    dof = sum(r['n'] - 1 for r in noglitch)
    log(f'   long-ramp darks only, {k:4s}: rms {np.sqrt(ss/dof):5.1f} DN/col, white expectation '
        f'{np.median([exp[k][rec.index(r)] for r in noglitch]):4.1f}')

# ---------------------------------------------------------------- 3. over hours
log('\n3. Over hours: the darks of one day referred to the day\'s mean map; per-dark means (DN per column), their')
log('   scatter across the day, and the expectation from the within-dark noise. Then the change of the static')
log('   map from dark to dark within the day, per pixel and per trace column sum (noise removed).')
rec.sort(key=lambda r: r['mjd'])
days, cur = [], [rec[0]]
for r in rec[1:]:
    if r['prog'] == cur[-1]['prog'] and r['mjd'] - cur[-1]['mjd'] < 1.0:
        cur.append(r)
    else:
        days.append(cur)
        cur = [r]
days.append(cur)
dayplot = None
for d in days:
    if len(d) < 3:
        continue
    Oday = np.concatenate([r['O'] for r in d]).mean(0)
    m = {k: [] for k in ('raw', 'c71', 'call')}
    e = {k: [] for k in m}
    th = []
    for r in d:
        Tb, b71, ball = series(r['O'] - Oday)
        for k, v, v0 in (('raw', Tb, r['ser'][0]), ('c71', Tb - b71, r['ser'][0] - r['ser'][1]),
                         ('call', Tb - ball, r['ser'][0] - r['ser'][2])):
            m[k].append(v.mean())
            e[k].append(np.std(v0, ddof=1)/np.sqrt(len(v0)))
        th.append((r['mjd'] - d[0]['mjd'])*24)
    nv = np.median([r['sig']**2/r['n'] for r in d])
    dP = np.stack([(r['Obar'] - Oday)[TR][:, LIT] for r in d])
    pxd = np.sqrt(max(rvar(dP) - nv*(1 - 1/len(d)), 0))
    nT = np.median([r['sigT']**2/r['n'] for r in d])
    csd = np.sqrt(max(rvar(dP.sum(1)) - nT*(1 - 1/len(d)), 0))
    log(f"  {d[0]['date']} program {d[0]['prog']}: {len(d)} darks over {th[-1]:.1f} h")
    for k, lab in (('raw', 'no correction'), ('c71', '71 unlit columns'), ('call', 'all unlit columns')):
        sc = np.std(m[k], ddof=1)
        log(f"     {lab:18s}: per-dark means {' '.join(f'{x:+5.1f}' for x in m[k])}; scatter {sc:4.1f}, "
            f"expected {np.sqrt(np.mean(np.square(e[k]))):4.1f}")
    log(f'     static map change within the day: per pixel {pxd:.1f} DN, per trace column sum {csd:.1f} DN/col')
    if dayplot is None or len(d) > len(dayplot[0]):
        dayplot = (th, m, e, d[0]['date'])

# ---------------------------------------------------------------- 4. 2022 dark, block averages
log('\n4. The 2022 dark (99 integrations, 7 s cadence), in blocks of B integrations: rms of block means (DN per column)')
g = next(r for r in rec if r['fs'].startswith('jw01130'))
Tb, b71, ball = g['ser']
for B in (1, 2, 5, 10, 20, 33):
    nb = len(Tb)//B
    out = []
    for v in (Tb, Tb - b71, Tb - ball):
        bm = v[:nb*B].reshape(nb, B).mean(1)
        out.append(np.std(bm, ddof=1))
    log(f'   B {B:3d}: no correction {out[0]:6.1f}, 71 unlit columns {out[1]:5.1f}, all unlit {out[2]:5.1f}'
        f'   (white from B=1: {np.std(Tb - b71, ddof=1)/np.sqrt(B):4.1f})')
quiet = np.r_[0:33, 66:99]
log(f'   outside the row-pair sweep (integrations 2-34, 67-99): rms per integration no correction '
    f'{np.std(Tb[quiet], ddof=1):.1f}, 71 unlit {np.std((Tb - b71)[quiet], ddof=1):.1f}, '
    f'all unlit {np.std((Tb - ball)[quiet], ddof=1):.1f}; white expectations {exp["raw"][rec.index(g)]:.1f}, '
    f'{exp["c71"][rec.index(g)]:.1f}, {exp["call"][rec.index(g)]:.1f} DN/col')

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
i = np.arange(len(Tb)) + 2
for v, c, lab in ((Tb, '0.6', 'no correction'), (Tb - b71, 'C0', 'row offsets from 71 unlit columns removed'),
                  (Tb - ball, 'C3', 'from all unlit columns')):
    ax[0].plot(i, v - np.median(v), '-', c=c, lw=1, label=lab)
ax[0].set_xlabel('integration')
ax[0].set_ylabel('group-1 trace offset - median (DN per column)')
ax[0].set_title('2022 dark, 7 s cadence: row-pair sweep crosses the trace', fontsize=10)
ax[0].legend(fontsize=7)
th, m, e, dd = dayplot
for k, c, lab in (('raw', '0.6', 'no correction'), ('c71', 'C0', '71 unlit columns'), ('call', 'C3', 'all unlit')):
    ax[1].errorbar(np.array(th) + {'raw': -0.1, 'c71': 0, 'call': 0.1}[k], m[k], e[k], fmt='o', c=c, ms=4, label=lab)
ax[1].axhline(0, c='0.85', lw=0.6)
ax[1].set_xlabel('hours since the first dark of the day')
ax[1].set_ylabel('per-dark mean offset vs the day (DN per column)')
ax[1].set_title(f'drift over a day ({dd})', fontsize=10)
ax[1].legend(fontsize=7)
dates = np.array([np.datetime64(r['date']) for r in rec])
ax[2].plot(dates, [r['S1'] for r in rec], 'o', c='C0', ms=4, label='mean trace column sum S1')
ax[2].plot(dates, [r['csc'] for r in rec], 's', c='C1', ms=4, label='column-to-column scatter')
ax[2].axhline(0, c='0.85', lw=0.6)
ax[2].set_ylabel('static error vs CRDS superbias (DN per column)')
ax[2].set_title('how far off the superbias is (lit columns, rows 11-19)', fontsize=10)
ax[2].legend(fontsize=7)
ax[2].tick_params(axis='x', labelrotation=30)
fig.tight_layout()
fig.savefig(DOC/'dark_reset_model.png', dpi=130)
(D/'dark_reset_model.txt').write_text('\n'.join(lines) + '\n')
