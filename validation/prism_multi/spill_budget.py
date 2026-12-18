"""Where the transit bias of the per-pixel schemes comes from, and the spill measured from the noise.

1. Budget. A box's depth is linear in its pixels' group differences: depth(F/Fbar) = sum over (k, r, c) of
   depth(w_k c_k / Fbar), w the weight a pixel's rate gives each kept group difference. Each term's bias is its depth
   minus its share of the box flux times the reference depth (box flags at 25 kDN, curve only); the terms add up to the
   bias spill_flag_test.py reports (unweighted mean over the boxes here). Terms are grouped by the pixel's role
   (source = flagged in the median ramp; row +-1, row +-2, column +-1, diagonal, +-2 rows x 1 column, far: the
   nearest source) and by the group difference against the nearest source's first flagged one (pre / flag / post).
2. Noise. Out of transit, block to block, a source's level at the start of its first flagged group difference
   fluctuates (photon noise of the groups before); the charge it cannot hold moves one for one, so a receiver's
   group difference there follows with slope s = dE/dX_p: the local spill per unit charge, which is what sets the
   transit bias (the transit moves the source the same way), measured without the transit. Compared with the spill
   law v2's coefficient and with the ratio excess / deficit of the median ramp.
  PRISM_ARCHIVE=1 python prism_multi/spill_budget.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/spill_budget.{txt,npz}
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

import flow_law as FL
import spill_flag_test as SF
import spill_law2 as S2
import spill_model as SM
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
sh = SM.sh
ROLES = [('row+-1', [(1, 0), (-1, 0)]), ('col+-1', [(0, 1), (0, -1)]), ('diag', [(1, 1), (1, -1), (-1, 1), (-1, -1)]),
         ('row+-2', [(2, 0), (-2, 0)]), ('2r x 1c', [(2, 1), (2, -1), (-2, 1), (-2, -1)])]
RNAMES = ['source'] + [r for r, _ in ROLES] + ['far']
GNAMES = ['pre', 'flag', 'post']
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def roles(flm):
    """role index per pixel (R, C) and the first flagged group difference of the nearest source within 2 rows / 1
    column (K where none), from the median-ramp flags flm (K, R, C)"""
    K = flm.shape[0]
    src = flm.any(0)
    kf = np.where(src, np.argmax(flm, 0), K)
    role = np.full(src.shape, len(RNAMES) - 1)
    for i, (_, offs) in reversed(list(enumerate(ROLES))):
        hit = np.zeros_like(src)
        for dr, dc in offs:
            hit |= sh(src, dr, dc)
        role[hit & ~src] = i + 1
    role[src] = 0
    kn = np.full(src.shape, K)
    for dr in (-2, -1, 0, 1, 2):
        for dc in (-1, 0, 1):
            if dr or dc:
                kn = np.minimum(kn, sh(kf, dr, dc))
    kn = np.where(src, kf, kn)
    return role, kn, kf


def budget(c, fl, V, role, kn, sel):
    """bias per (role, group class) for the boxes sel (indices into V['hi']), mean over those boxes, ppm"""
    keep = ~fl
    keep[:, 0] |= ~keep.any(1)
    w = keep/keep.sum(1, keepdims=True)
    bc, hi, Pinv = V['bc'], V['hi'], V['Pinv']
    dref = -(Pinv @ V['ref'])[2]                                       # (nhi,)
    K = c.shape[1]
    out = np.zeros((len(RNAMES), 3))
    tot = []
    for j in sel:
        cols = bc[hi[j]]
        T = (w[..., cols]*c[..., cols]).astype(float)                   # (nb, K, R, 3)
        Fbar = T.sum((1, 2, 3)).mean()
        T /= Fbar
        d = -(Pinv @ T.reshape(len(T), -1))[2].reshape(T.shape[1:])
        b = d - T.mean(0)*dref[j]                                       # (K, R, 3)
        tot.append(b.sum())
        kk = np.arange(K)[:, None, None]
        gc = np.where(kk < kn[None, :, cols], 0, np.where(kk == kn[None, :, cols], 1, 2))
        rl = np.broadcast_to(role[None, :, cols], b.shape)
        for ri in range(len(RNAMES)):
            for gi in range(3):
                out[ri, gi] += b[(rl == ri) & (gc == gi)].sum()
    return out/max(len(sel), 1)*1e6, np.array(tot)*1e6


def detrend(y, oot):
    """residual of each series (nb, ...) about its running median over 15 out-of-transit blocks"""
    r = np.full(y.shape, np.nan, np.float32)
    r[oot] = y[oot] - median_filter(y[oot], size=(15,) + (1,)*(y.ndim - 1), mode='nearest')
    return r


def noise_slopes(V, c, flm, role, kf, sel):
    """per source in boxes sel: the slope of each receiver's group difference at the source's first flagged one on
    the source's level at its start (out of transit), with the control (one group difference earlier)"""
    X, intr = V['X'], V['intr']
    oot = ~intr
    rows = []
    cols = np.unique(V['bc'][V['hi'][sel]].ravel())
    src = flm.any(0)
    for cc in cols:
        for p in np.where(src[:, cc])[0]:
            k = kf[p, cc]
            if k < 1 or p < 2 or p > 21:
                continue
            a = detrend(X[:, k, p, cc].astype(float), oot)[oot]
            a0 = detrend(X[:, k - 1, p, cc].astype(float), oot)[oot]
            for dr in (-2, -1, 1, 2):
                for dc in (-1, 0, 1):
                    q = (p + dr, cc + dc)
                    if flm[k, q[0], q[1]]:
                        continue
                    e = detrend(c[:, k, q[0], q[1]].astype(float), oot)[oot]
                    e0 = detrend(c[:, k - 1, q[0], q[1]].astype(float), oot)[oot]
                    s = (a*e).sum()/(a*a).sum()
                    se = np.sqrt(((e - s*a)**2).sum()/(len(a) - 1)/(a*a).sum())
                    s0 = (a0*e0).sum()/(a0*a0).sum()
                    rows.append((p, cc, dr, dc, k, s, se, s0, a.std(), e.std()))
    return np.array(rows)


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    vf = FL.visit_files()
    res, ns = {}, {}
    for v in TB.VISITS:
        V = SF.load_visit(v, vf)
        X, dY0, fl, fw = V['X'], V['dY0'], V['fl'], V['fw']
        flm = SF.flags_b(V['Xmed'][None])[0]
        role, kn, kf = roles(flm)
        pkh = V['pk'][V['hi']]
        sel = np.where(pkh >= 50e3)[0]
        cin, cout = S2.redistribution(V['Xin']).astype(np.float32), S2.redistribution(V['Xout']).astype(np.float32)
        c = dY0 - (cout[None] + fw*(cin - cout)[None])
        del cin, cout
        res[(v, 'own   curve')] = budget(dY0, fl, V, role, kn, sel)
        res[(v, 'grow  5x3, curve + flows')] = budget(c, SF.grow(fl, 2), V, role, kn, sel)
        ns[v] = noise_slopes(V, c, flm, role, kf, sel)
        sp = SF.spill_v2(X, c, fl)
        res[(v, 'own   curve + flows clipped')] = budget(c, fl, V, role, kn, sel)
        c -= sp
        res[(v, 'own   curve + flows + spill v2')] = budget(c, fl, V, role, kn, sel)
        dXm = np.diff(V['Xmed'], axis=0)
        settled = np.cumsum((dXm < 0.1*np.maximum(dXm[:1], 1)) & (V['Xmed'][:-1] > 25e3), axis=0) > 0
        trans = np.broadcast_to(flm & ~settled, fl.shape)
        res[(v, 'hyb2  spill v2, nbrs skip filling')] = budget(c, fl | (SF.grow(trans, 2) & ~fl), V, role, kn, sel)
        # the spill law's own correction, regressed on the source level the same way (for comparison)
        c[:] = sp
        ns[(v, 'law')] = noise_slopes(V, c, flm, role, kf, sel)
        log(f'{v}: {len(sel)} boxes with peak > 50 kDN, {len(ns[v])} source-receiver pairs')
        del V, X, dY0, fl, c, sp
    groups = {'TRAPPIST-1 (5 visits)': [v for v in TB.VISITS if v.startswith('trappist1')], 'WASP-39': ['wasp39']}
    schemes = sorted({k[1] for k in res}, key=lambda s: list(dict.fromkeys(k[1] for k in res)).index(s))
    log('\n=== 1. bias budget, boxes with peak > 50 kDN: ppm by pixel role (nearest source) and group difference '
        '(pre / at / after the nearest source\'s first flagged one); mean over boxes')
    for name in schemes:
        for gname, vv in groups.items():
            n = [len(res[(v, name)][1]) for v in vv]
            B = sum(res[(v, name)][0]*m for v, m in zip(vv, n))/max(sum(n), 1)
            tot = np.concatenate([res[(v, name)][1] for v in vv])
            log(f'\n  {name}, {gname}: total {tot.mean():+7.0f} ppm (+-{tot.std()/np.sqrt(len(tot)):.0f} box scatter, '
                f'{len(tot)} boxes)')
            log('    ' + ' '*10 + ''.join(f'{g:>9s}' for g in GNAMES) + '      sum')
            for ri, rn in enumerate(RNAMES):
                if np.abs(B[ri]).max() >= 0.5:
                    log(f'    {rn:10s}' + ''.join(f'{x:+9.0f}' for x in B[ri]) + f' {B[ri].sum():+8.0f}')
    log('\n=== 2. spill per unit source charge from the noise (out of transit, block to block): slope of the '
        'receiver\'s group difference at the source\'s first flagged one on the source\'s level at its start')
    for gname, vv in groups.items():
        R = np.concatenate([ns[v] for v in vv])
        L = np.concatenate([ns[(v, 'law')] for v in vv])
        for dr, dc, lab in ((1, 0, 'row +-1'), (2, 0, 'row +-2'), (0, 1, 'col +-1'), (1, 1, 'diag'),
                            (2, 1, '2r x 1c')):
            m = (np.abs(R[:, 2]) == dr) & (np.abs(R[:, 3]) == dc)
            if m.sum() < 3:
                continue
            w = 1/R[m, 6]**2
            mu, e = (R[m, 5]*w).sum()/w.sum(), 1/np.sqrt(w.sum())
            chi = (((R[m, 5] - mu)/R[m, 6])**2).sum()
            ml = (np.abs(L[:, 2]) == dr) & (np.abs(L[:, 3]) == dc)
            wl = 1/L[ml, 6]**2
            log(f'  {gname:22s} {lab:8s} n {m.sum():4d}: noise slope {mu:+.4f} +- {e:.4f} (chi2 {chi:6.1f}/{m.sum() - 1}), '
                f'control one group earlier {np.median(R[m, 7]):+.4f}; law v2 correction regressed the same way '
                f'{(L[ml, 5]*wl).sum()/wl.sum():+.4f}')
    np.savez(OUT/'spill_budget.npz', **{f'{k[0]}|{k[1]}' if isinstance(k, tuple) else k: v for k, v in ns.items()},
             **{f'budget|{k[0]}|{k[1]}': v[0] for k, v in res.items()}, **{f'tot|{k[0]}|{k[1]}': v[1] for k, v in res.items()})
    (OUT/'spill_budget.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
