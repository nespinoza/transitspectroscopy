"""Where does the light of a pixel above the signal limit go? Measured on the median ramps, for a per-pixel flag.

Per-pixel flags (each pixel's rate from its own groups below the limit L) bias transit depths because the pixels next
to a flagged one keep collecting the charge it can no longer hold (saturation_cut.py C/E: -379 ppm on WASP-39 at
clamp - 2 kDN). To correct those neighbours, the spill must be predicted from what is observed:
  deficit of a flagged pixel p in group difference k:  out_p,k = F_p - dY_p,k
(F_p = its light per group, the mean of its response-corrected group differences below L; dY = response-corrected
group difference, curve extrapolated above 50 kDN), and the neighbour q at offset o from p receives c_o out_p,k.
Here: for every unflagged pixel q next to a flagged one, its excess over its own light (its mean group difference
while nothing within 2 rows / 1 column is flagged), regressed on the deficits of its flagged neighbours, per offset:
rows +-1, +-2, columns +-1, diagonals. Row +-1 also gets a light-side term out_p (w_q - 1/2), w_q = F_q/(F_p-1 + F_p+1)
(the brighter side of p takes more if the spill follows where the light lands in p). Per visit (training visits that
reach the limit) and pooled; then the pooled law's residual excess as a fraction of the excess.
  PRISM_ARCHIVE=1 python prism_multi/spill_law.py [L=50000]     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/spill_law.{txt,npz}
"""
import sys
from pathlib import Path

import numpy as np

import flow_law as FL
import joint_depletion as JD
import pixel_boundary_compare as PC
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
TH = np.load(OUT/'retrain_defaults.npz')['50000|M2 clip|train'][:6]
L = float(next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('L=')), 5e4))
OFFS = [(-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
NAMES = ['row-1', 'row+1', 'row-2', 'row+2', 'col-1', 'col+1', 'dg-1-1', 'dg-1+1', 'dg+1-1', 'dg+1+1', 'side']
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def sh(a, dr, dc):
    """a[..., r - dr, c - dc] at [..., r, c]: the value of the pixel at offset -o from here (the source p = q - o)"""
    return np.roll(np.roll(a, dr, -2), dc, -1)


def samples(X):
    Y = X*(1 + TB.curve(TH, X))
    dY = np.diff(Y, axis=0)
    flag = np.cumsum(X[1:] > L, axis=0) > 0                          # (K, R, C): group difference ends above L
    nk = (~flag).sum(0)
    F = np.where(nk > 0, (dY*~flag).sum(0)/np.maximum(nk, 1), 0)
    out = np.where(flag, F[None] - dY, 0)                             # deficit of flagged pixels
    near = np.zeros_like(flag)
    for dr in (-2, -1, 0, 1, 2):
        for dc in (-1, 0, 1):
            near |= sh(flag, dr, dc)
    quiet = ~near
    nq = quiet.sum(0)
    base = np.where(nq >= 2, (dY*quiet).sum(0)/np.maximum(nq, 1), np.nan)
    fe = np.stack([sh(out, dr, dc) for dr, dc in OFFS])               # deficit of the source at each offset
    up, dn = sh(F, 1, 0), sh(F, -1, 0)                                # light of p's two row neighbours, seen from q
    # for q at row +1 of p (o = (1, 0)): p = q - 1, p's other neighbour is q - 2
    w_plus = F/np.maximum(F + sh(F, 2, 0), 1)                          # q = p + 1
    w_minus = F/np.maximum(F + sh(F, -2, 0), 1)                        # q = p - 1
    side = fe[1]*(w_plus[None] - 0.5) + fe[0]*(w_minus[None] - 0.5)
    del up, dn
    m = (~flag) & near & np.isfinite(base)[None] & (fe.sum(0) > 0)
    m[:, :2] = m[:, -2:] = False
    m[..., :17] = m[..., 499:] = False
    for a in (-1, 0, 1):
        m[..., np.clip(FL.HOT + a, 0, 511)] = False
    exc = (dY - base[None])[m]
    A = np.column_stack([fe[:, m].T, side[m]])
    k, r, c = np.where(m)
    return exc, A, np.c_[k, r, c], F


def fit(exc, A):
    keep = np.abs(A).sum(0) > 0
    a = np.zeros(A.shape[1])
    a[keep] = np.linalg.lstsq(A[:, keep], exc, rcond=None)[0]
    return a


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    vf = FL.visit_files()
    held = [v for v in vf if v.startswith(JD.HELD)] + ['wasp19b']
    sd = np.load(OUT/'saturation_depth.npz')
    reach = [v for v in vf if v in sd.files and sd[v][4] > 0]          # some pixel above 50 kDN at the last group
    log(f'limit L = {L/1e3:.0f} kDN; {len(reach)} visits with pixels above 50 kDN ({sum(v in held for v in reach)} '
        'held out)')
    log(f'  {"visit":32s} {"n":>5s} {"centre":>6s} ' + ' '.join(f'{n:>7s}' for n in NAMES)
        + '   sum(direct)  resid/excess')
    pool, res = {'train': [], 'held': []}, {}
    for v in sorted(reach):
        X, _ = FL.levels(v, vf)
        exc, A, idx, F = samples(X)
        if len(exc) < 20:
            continue
        a = fit(exc, A)
        cen = PC.centre(F)
        rr = np.sqrt(((exc - A @ a)**2).sum()/(exc**2).sum())
        res[v] = np.r_[a, cen, len(exc)]
        pool['held' if v in held else 'train'].append((exc, A))
        log(f'  {v:32s} {len(exc):5d} {cen:6.2f} ' + ' '.join(f'{x:+7.3f}' for x in a)
            + f'   {a[:10].sum():+.3f}   {rr:.3f}')
    exc = np.concatenate([p[0] for p in pool['train']])
    A = np.concatenate([p[1] for p in pool['train']])
    a = fit(exc, A)
    log(f'\npooled training law ({len(exc)} samples): ' + ' '.join(f'{n} {x:+.3f}' for n, x in zip(NAMES, a))
        + f'   sum(direct) {a[:10].sum():+.3f}')
    for k, ps in pool.items():
        for (e, Aa), v in zip(ps, [v for v in sorted(res) if (v in held) == (k == 'held')]):
            log(f'  {k:5s} {v:32s} residual / excess: pooled law {np.sqrt(((e - Aa @ a)**2).sum()/(e**2).sum()):.3f}'
                f'   own fit {np.sqrt(((e - Aa @ fit(e, Aa))**2).sum()/(e**2).sum()):.3f}')
    np.savez(OUT/'spill_law.npz', pooled=a, names=np.array(NAMES), **{f'v|{v}': x for v, x in res.items()})
    (OUT/'spill_law.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
