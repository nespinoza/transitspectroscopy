"""Apply a trained pixel_phys.py model to all reduced columns of a held-out visit, not only the patch.

The shared physics (response, sharing, saturation) of phys_<from> is kept fixed; per block of 36
columns (the patch shape, so the compiled model is reused) the held-out fit of pixel_phys.py is
repeated: light of every pixel, walls of pixels with a plateau, first group, zero-point offsets.
Walls of pixels without a plateau take the patch fit where it overlaps, else its median.
  python prism_multi/pixel_apply_wide.py <new tag> <from tag> <visit> <run args of from tag ...>
Output: runs/prism_multi/pixel/phys_<new tag>.npz (same keys as pixel_phys.py) and .log
"""

import sys
import time
from pathlib import Path

import numpy as np

TAG, FROM, VISIT, RUNARGS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
OUT = Path('runs/prism_multi/pixel')
sys.argv = ['pixel_phys.py', '_wide', '0', f'test{VISIT}'] + RUNARGS
src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
P = {'__name__': 'pp', '__file__': 'prism_multi/pixel_phys.py'}
exec(compile(src, 'prism_multi/pixel_phys.py', 'exec'), P)
jnp, predict, fit_offset, misfit, run = (P[k] for k in ('jnp', 'predict', 'fit_offset', 'misfit', 'run'))
sigma_of, gains, class_masks, LAMP, C, NR, NC = (P[k] for k in ('sigma_of', 'gains', 'class_masks', 'LAMP',
                                                                 'C', 'NR', 'NC'))
logf = OUT/f'phys_{TAG}.log'
logf.write_text('')


def log(s):
    print(s, flush=True)
    with open(logf, 'a') as f:
        f.write(s + '\n')


zf = np.load(OUT/f'phys_{FROM}.npz')
h, wq_patch, pcols = jnp.asarray(zf['h']), zf['wq'], zf['cols']
src_ = [OUT/n for n in ('medians.npz', 'medians_extra.npz', 'medians_new.npz') if VISIT in np.load(OUT/n).files][0]
z = np.load(src_)
rows, cols_all = z['rows'], z['cols']
R = z[VISIT].astype(float).copy()
for rr, cc in C.HOT:                                   # hot pixels as pixel_phys.py
    if rr in rows and cc in cols_all:
        i, j = list(rows).index(rr), list(cols_all).index(cc)
        R[:, i, j] = 0.5*(R[:, i, j - 1] + R[:, i, j + 1])
ng = R.shape[0]
starts = list(range(0, len(cols_all) - NC + 1, NC))
if starts[-1] + NC < len(cols_all):
    starts.append(len(cols_all) - NC)                  # last block overlaps; its new columns only

lam_all, wq_all, off_all = (np.full((NR, len(cols_all)), np.nan) for _ in range(3))
S_all = np.full(R.shape, np.nan)
fgs = []
t0 = time.time()
log(f'phys_{FROM} applied to {VISIT}, columns {cols_all[0]}-{cols_all[-1]} in {len(starts)} blocks of {NC}')
done = np.zeros(len(cols_all), bool)
for s in starts:
    sl = slice(s, s + NC)
    cb = cols_all[sl]
    D = R[:, :, sl]
    wq0 = np.full((NR, NC), np.median(wq_patch))
    for j, c in enumerate(cb):
        if c in pcols:
            wq0[:, j] = wq_patch[:, list(pcols).index(c)]
    MT = (D[-1] - D[-2] < 0.02*D[0]) & (D[-1] > 5.2e4)
    Dj, SGj, MTj, wqj = jnp.asarray(D), jnp.asarray(sigma_of(D)), jnp.asarray(MT), jnp.asarray(wq0)

    def loss_b(v):
        wt = jnp.where(MTj, v[NR*NC:2*NR*NC].reshape(NR, NC), wqj)
        S, _, _ = predict(jnp.exp(v[:NR*NC].reshape(NR, NC)), wt, h, v[-1], ng)
        S = S + fit_offset(Dj, S, SGj)
        return misfit(Dj, S, SGj) + 0.5*v[-1]**2

    v0 = np.r_[np.log(np.maximum(np.asarray(LAMP(D[0])), 5.)).ravel(), wq0.ravel(), 0.]
    rl = run(loss_b, v0, 3000)
    v = rl.x
    lam = np.exp(v[:NR*NC].reshape(NR, NC))
    wqb = np.where(MT, v[NR*NC:2*NR*NC].reshape(NR, NC), wq0)
    S = np.asarray(predict(jnp.asarray(lam), jnp.asarray(wqb), h, v[-1], ng)[0])
    off = np.asarray(fit_offset(Dj, jnp.asarray(S), SGj))
    new = ~done[sl]
    idx = np.arange(s, s + NC)[new]
    S_all[:, :, idx] = (S + off)[:, :, new]
    lam_all[:, idx], wq_all[:, idx], off_all[:, idx] = lam[:, new], wqb[:, new], off[:, new]
    done[sl] = True
    fgs.append(1 + 0.01*v[-1])
    mg = np.abs(gains(S + off, np) - gains(D, np))
    log(f'  columns {cb[0]}-{cb[-1]}: {rl.nit} iterations, first group {fgs[-1]:.4f}, {int(MT.sum())} walls fitted, '
        f'peak {D.max()/1e3:.1f} kDN, median |miss| {np.median(mg[D > 1e3]):.0f} DN; {time.time() - t0:.0f} s')

SGT = sigma_of(R)
mg = np.abs(gains(S_all, np) - gains(R, np))
log('median |miss| of the counts gained per group (DN), and in units of the noise, all columns:')
for lab, sel in class_masks(R):
    if sel.any():
        log(f'  {lab:28s}: {np.median(mg[sel]):6.0f} DN, {np.median((mg/SGT)[sel]):6.1f} sigma ({int(sel.sum())})')
np.savez(OUT/f'phys_{TAG}.npz', h=np.asarray(h), wq=wq_all, rows=rows, cols=cols_all, test=VISIT,
         test_model=S_all, test_recorded=R, test_light=lam_all, test_wq=wq_all, test_off=off_all,
         test_fg=np.array(fgs), block_starts=np.array(starts), kxy='kxy' in RUNARGS, pwwide='pwwide' in RUNARGS)
log(f'done in {time.time() - t0:.0f} s')
