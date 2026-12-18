"""One loss function of counts for every full pixel, with the light that really falls on it from a sub-pixel profile.

Picture. A pixel keeps all the charge of its light until it clamps (before that it only shares with its neighbours,
which stays in the box). Past the clamp, of the light that keeps arriving on it a fraction lam(x) is lost, x being the
light arrived on it since it clamped; right after the clamp lam is high (the transition) and it settles to lam_ss:
  cumulative loss  Lam(x) = lam_ss x + H (1 - exp(-x / xH)),   x = Q - theta >= 0,   Lam = 0 for x < 0
  Q      light arrived on the pixel up to a read, from where the light falls: (profile fraction of the pixel) x (column
         light per group) x (read index + 1) (the light of the first read is one group's worth, as in our levels)
  theta  light arrived when it clamps: its recorded level crosses its clamp (measured on the sky in other visits) - M,
         interpolated between reads, converted with the same arrival rate
Box conservation per group difference k: lost_k = box light per group - box sum = sum_sources Lam(Q_k+1 - theta) -
Lam(Q_k - theta). The transit sees d lost / d light = lam at the levels reached, so lam(x at the end of the ramp)
decides the bias: a pixel that clamped late is still in its transition.
Fit (lam_ss, H, xH) on the training visits (one full row per column; median ramps), score held-out TRAPPIST-1 and
WASP-19 b; profile light against the recorded early rate (the share lost before the fill depends on where the light
sits in the pixel).
  PRISM_ARCHIVE=1 python prism_multi/spill_lossfun.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/spill_lossfun.{txt,npz}
"""
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import flow_law as FL
import joint_depletion as JD
import spill_law2 as S2
import spill_loss as SPL
import spill_model as SM
import spill_subpix as SP
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
M = 150.0
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def Lam(x, p):
    lss, H, xH = p
    x = np.maximum(x, 0.0)
    return lss*x + H*(1 - np.exp(-x/max(xH, 1.0)))


def clamp_arrival(Xj, Cj, Lj):
    """light arrived on a source when its recorded level crosses Cj - M (interpolated between reads); inf if never"""
    above = np.where(Xj >= Cj - M)[0]
    if not len(above):
        return np.inf
    kc = above[0]
    if kc == 0:
        return Lj*1.0
    t = (kc - 1) + (Cj - M - Xj[kc - 1])/max(Xj[kc] - Xj[kc - 1], 1.0)
    return Lj*(t + 1)


def visit_data(v, vf, light='profile'):
    X, _ = FL.levels(v, vf)
    dQ = np.diff(S2.resp(X), axis=0)
    cM2 = dQ - S2.redistribution(X)
    FL.LFILL = 5e4
    fl = SM.flagged(X)
    K = dQ.shape[0]
    lit = np.where((X[1] - X[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    W, par = SP.column_profiles(cM2[0], np.unique(bc.ravel()))
    Xcl = SPL.clamp_frame(v, vf)
    boxes = []
    for b in bc:
        f = fl[:, :, b]
        if not f.any():
            continue
        k0 = int(np.argmax(f.any((1, 2))))
        if k0 < 1 or not np.isfinite(W[:, b]).all():
            continue
        rr, cc = np.where(f.any(0))
        if len(np.unique(rr)) > 1:                                    # one full row per column only (for now)
            continue
        kf = np.argmax(f[:, rr, cc], 0)
        B = dQ[:, :, b].sum((1, 2))
        Lbox = B[:k0].mean()
        Fcol = dQ[:k0][:, :, b].sum(1).mean(0)
        Lprof = W[rr, b[cc]]*Fcol[cc]
        Lrec = np.array([dQ[:max(j, 1), r_, b[c_]].mean() for r_, c_, j in zip(rr, cc, kf)])
        Lj = Lprof if light == 'profile' else Lrec
        Cj = Xcl[rr, b[cc]]
        Cj = np.where(np.isfinite(Cj), Cj, X[:, rr, b[cc]].max(0) + M)
        th = np.array([clamp_arrival(X[:, r_, b[c_]], C, L) for r_, c_, C, L in zip(rr, cc, Cj, Lj)])
        Q = Lj[None]*(np.arange(K + 1)[:, None] + 1.0)                    # (K+1, nsrc) light arrived at each read
        boxes.append(dict(v=v, b0=int(b[0]), k0=k0, K=K, lost=Lbox - B, Lbox=Lbox, Q=Q, th=th, Lj=Lj, Lrec=Lrec,
                          Lprof=Lprof, off=par[b[cc], 0] - rr))
    return boxes


def predict(bx, p):
    """lost charge per group difference (K,) predicted for a box"""
    Lc = Lam(bx['Q'] - bx['th'][None], p)                              # (K+1, nsrc)
    return np.diff(Lc, axis=0).sum(1)


def residuals(p, boxes):
    r = []
    for bx in boxes:
        k = np.arange(bx['k0'], bx['K'])
        r.append((bx['lost'][k] - predict(bx, p)[k])/bx['Lbox'])
    return np.concatenate(r)


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    vf = FL.visit_files()
    sd = np.load(OUT/'saturation_depth.npz')
    vis = sorted(v for v in vf if v in sd.files and sd[v][4] > 0)
    held = [v for v in vis if v.startswith(JD.HELD)] + ['wasp19b', 'wasp39']
    res = {}
    for light in ('profile', 'recorded'):
        boxes = []
        for v in vis:
            try:
                boxes += visit_data(v, vf, light)
            except Exception as e:                                   # noqa: BLE001
                print(f'  {v}: skipped ({e})', flush=True)
        tr = [b for b in boxes if b['v'] not in held]
        te = [b for b in boxes if b['v'] in held and b['v'] != 'wasp39']
        fits = {}
        for name, p0, lo, hi in (('steady fraction only', [0.2, 0, 1], [0, 0, 1], [1, 1e-9, 2]),
                                 ('steady + transition', [0.18, 1000, 8000], [0, 0, 300], [1, 2e4, 1e5])):
            sol = least_squares(residuals, p0, args=(tr,), bounds=(lo, hi), loss='soft_l1', f_scale=0.01)
            fits[name] = sol.x
            rt, re_ = residuals(sol.x, tr), residuals(sol.x, te)
            log(f'{light:8s} light, {name:22s}: lam_ss {sol.x[0]:.3f}  H {sol.x[1]:6.0f} DN  xH {sol.x[2]:6.0f} DN | '
                f'lost-per-group residual / box light: train rms {np.sqrt(np.mean(rt**2))*100:.2f}% (robust '
                f'{1.4826*np.median(np.abs(rt))*100:.2f}%), held-out TRAPPIST-1 + WASP-19 b rms '
                f'{np.sqrt(np.mean(re_**2))*100:.2f}% (robust {1.4826*np.median(np.abs(re_))*100:.2f}%)')
        res[light] = (fits, boxes)
        # zero-loss reference: how big is the loss itself
        r0 = residuals([0, 0, 1], te)
        log(f'          (no loss: held-out rms {np.sqrt(np.mean(r0**2))*100:.2f}%)')
    p = res['profile'][0]['steady + transition']
    log('\n=== the transit sees lam at the end of the ramp: lam(x_end) = lam_ss + H/xH exp(-x_end/xH) for the sources of '
        'held-out TRAPPIST-1 boxes (profile light)')
    for bx in res['profile'][1]:
        if bx['v'].startswith('trappist1_1331') or bx['v'] == 'trappist1_9256o013':
            xe = bx['Q'][-1] - bx['th']
            lam_end = np.where(xe > 0, p[0] + p[1]/p[2]*np.exp(-np.maximum(xe, 0)/p[2]), 0.0)
            log(f'  {bx["v"]:22s} box {bx["b0"]}: x_end ' + ' '.join(f'{x/1e3:5.1f}k' for x in xe) + '  lam_end '
                + ' '.join(f'{x:.3f}' for x in lam_end) + '  recorded/profile light '
                + ' '.join(f'{a/b_:.3f}' for a, b_ in zip(bx['Lrec'], bx['Lprof'])))
    np.savez(OUT/'spill_lossfun.npz', **{f'{lt}|{n}': x for lt, (fits, _) in res.items() for n, x in fits.items()})
    (OUT/'spill_lossfun.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
