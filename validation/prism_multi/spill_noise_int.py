"""The charge a box loses as its sources fill, per unit of their extra charge, from the noise of single integrations.

Out of transit, integration to integration, a source's level at the start of its filling group difference k
fluctuates (photon noise of the earlier groups). One more unit of charge there makes it reach its clamp earlier and
pass one more unit after it, and the box (11 trace rows x 3 columns, curve-corrected sum, every pixel) keeps all of it
except the lost part: dB_k / d(sources' level at the start of k) = -lam, the local lost fraction the transit needs
(the transit moves the sources the same way), measured without the transit. Blocks of 20 integrations shrink the
lever arm as much as the noise; single integrations are sqrt(20) more precise (prism_fetch_pix.py).
Regression per box and group difference, on detrended out-of-transit integrations (running median of 101), with the
box's light in the group differences before its first flag as a second regressor (flux / pointing changes, which move
both), integrations with a > 5 sigma outlier (cosmic rays) dropped. Control: the same regression one group difference
earlier, before any flag, where the box conserves charge (expected 0).
  PRISM_ARCHIVE=1 python prism_multi/spill_noise_int.py <visit> [...]   (from validation/, PYTHONPATH=prism_multi)
Sources are split by state in k (median out-of-transit ramp, clamp measured in other visits): fill (reaches its
clamp during k), pre (above the limit, does not reach it), full (at its clamp all along: no lever arm, its loss is
proportional to its light and needs only the static ratio); one slope for the fill and one for the pre sources.
Output: runs/prism_multi/diff/spill_noise_int_<visit>.npy (per box-group: box, k, k - k0, lam_fill, err, lam_pre,
        err, control, median-ramp deficits fill / pre / full, lost, sources' light, counts fill / pre / full, peak,
        flux coefficient)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

import flow_law as FL
import spill_flag_test as SF
import spill_loss as SPL
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
WIN = 101
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def load_pix(v):
    raw, bg, mid = [], [], []
    for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/pix/pix_{v}-seg*.npz'))):
        z = np.load(f)
        raw.append(z['raw'])
        bg.append(z['bg'])
        mid.append(z['int_mid'])
        rows, cols, sb = z['rows'], z['cols'], z['superbias']
        h = json.loads(str(z['header']))
    return np.concatenate(raw), np.concatenate(bg), np.concatenate(mid), rows, cols, sb, h


def robust_z(y):
    m = np.median(y, 0)
    s = 1.4826*np.median(np.abs(y - m), 0)
    return np.abs(y - m)/np.maximum(s, 1e-9)


def main():
    vf = FL.visit_files()
    for v in sys.argv[1:]:
        raw, bg, mid, rows, cols, sb, h = load_pix(v)
        V = SF.load_visit(v, vf)
        Xmed, bc, hi, Xout = V['Xmed'], V['bc'], V['hi'], V['Xout']
        flm = SF.flags_b(Xmed[None])[0]
        K = flm.shape[0]
        bad = TB.bad_mask(Xmed)
        Xcl = SPL.clamp_frame(v, vf)
        # transit mask per integration from the blocks (+-2 blocks margin)
        tb = V['t']/24 + 0                                               # hours -> days relative
        tblk = np.concatenate([np.load(f)['mid_time'][TB.SKIP:] if i == 0 else np.load(f)['mid_time']
                               for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz')))])
        intr_b = V['intr']
        idx = np.where(intr_b)[0]
        lo, hi_t = tblk[max(idx.min() - 2, 0)], tblk[min(idx.max() + 2, len(tblk) - 1)]
        keep = (mid >= tblk[0]) & ((mid < lo) | (mid > hi_t))
        del V, tb
        n = keep.sum()
        rw = rows - FL.RW[0]                                             # rows in the 24-row frame
        pk = Xmed[-1][:, bc].max((0, 2))
        log(f'{v}: {len(mid)} integrations, {n} out of transit used; rows {rows[0]}-{rows[-1]}, {len(cols)} columns')
        res = []
        for j, bi in enumerate(hi):
            b = bc[bi]
            if pk[bi] < 50e3 or not np.isin(b, cols).all():
                continue
            ci = np.searchsorted(cols, b)
            R = (raw[keep][:, :, :, ci].astype(np.float32) - sb[None, None][..., ci]
                 - bg[keep][:, :, None, ci])                              # (n, ng, nr, 3) bias-subtracted reads
            Rn = np.median(np.stack([np.roll(R, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
            R = np.where(bad[rw][:, b][None, None], Rn, R)
            del Rn
            X = R - R[:, :1] + (R[:, 1:2] - R[:, :1])
            dQ = np.diff(SF.resp(SF.TH_M2, X), axis=1)                    # (n, K, nr, 3)
            del X
            f = flm[:, rw][:, :, b]                                       # (K, nr, 3)
            if not f.any():
                continue
            k0 = int(np.argmax(f.any((1, 2))))
            if k0 < 1:
                continue
            src = f.any(0)
            rr, cc = np.where(src)
            kf = np.argmax(f[:, rr, cc], 0)
            B = dQ.sum((2, 3))                                            # (n, K)
            nsr, nsc = np.where(~src)
            Bo = np.diff(SF.resp(SF.TH_M2, Xout[:, rw][:, :, b]), axis=0).sum((1, 2))
            Lboxo = Bo[:k0].mean()
            qo = np.diff(SF.resp(SF.TH_M2, Xout[:, rw[rr], b[cc]]), axis=0)          # (K, nsrc)
            Lho = np.array([qo[:max(k, 1), i].mean() for i, k in enumerate(kf)])
            Xo = Xout[:, rw[rr], b[cc]]                                    # (K+1, nsrc) median out-of-transit levels
            Co = Xcl[rw[rr], b[cc]]
            Co = np.where(np.isfinite(Co), Co, Xo.max(0))                 # unmeasured clamp: the pixel's own top
            dXo = np.diff(Xo, axis=0)
            eps = 1.0
            Qp = (SF.resp(SF.TH_M2, Xo + eps) - SF.resp(SF.TH_M2, Xo - eps))/(2*eps)   # local response, light per DN
            for k in range(k0, K):
                on = kf <= k
                # state of each flagged source in k: full (at its clamp all along), fill (reaches it during k),
                # pre (above the limit, does not reach it)
                fill, pre, full = SF.source_states(Xo, Lho, kf, on, k)
                # the clamp is a voltage: the distance to it is set by the read itself (reset level, the charge
                # before the first read and since); regressor = the read at k in light units (local response)
                aR = (R[:, k, rr, cc] - R[:, 0, rr, cc])*Qp[k][None]
                cols_ = [aR[:, fill].sum(1), aR[:, pre].sum(1)]
                g = (R[:, k0, nsr, nsc] - R[:, 0, nsr, nsc]).sum(1)           # other pixels' charge before the flag
                a0 = ((R[:, k - 1, rr, cc] - R[:, 0, rr, cc])*Qp[k - 1][None]*on).sum(1)
                Y = np.column_stack([B[:, k]] + cols_ + [g, B[:, k - 1], a0])
                Y = Y - median_filter(Y, size=(WIN, 1), mode='nearest')
                ok = (robust_z(Y) < 5).all(1)
                Yk = Y[ok]
                use = [i for i, m in enumerate((fill, pre)) if m.any()]
                A1 = np.column_stack([Yk[:, 1 + i] for i in use] + [Yk[:, 3]])
                th, *_ = np.linalg.lstsq(A1, Yk[:, 0], rcond=None)
                r = Yk[:, 0] - A1 @ th
                cov = np.linalg.inv(A1.T @ A1)*(r @ r)/(len(r) - A1.shape[1])
                lam = {('fill', 'pre')[i]: (-th[n], np.sqrt(cov[n, n])) for n, i in enumerate(use)}
                ctrl = -(Yk[:, 5] @ Yk[:, 4])/max(Yk[:, 5] @ Yk[:, 5], 1e-9)       # one group earlier
                Do = (Lho - qo[k])
                lf, ef = lam.get('fill', (np.nan, np.nan))
                lp, ep = lam.get('pre', (np.nan, np.nan))
                res.append((j, k, k - k0, lf, ef, lp, ep, ctrl, Do[fill].sum(), Do[pre].sum(), Do[full].sum(),
                            Lboxo - Bo[k], Lho[on].sum(), fill.sum(), pre.sum(), full.sum(), pk[bi], th[-1]))
                log(f'  box {j:2d} (cols {b[0]}-{b[2]}) k {k} (+{k - k0}): sources fill/pre/full {fill.sum()}/{pre.sum()}/'
                    f'{full.sum()}: lam_fill {lf:+.3f}+-{ef:.3f}  lam_pre {lp:+.3f}+-{ep:.3f}  (flux {th[-1]:+.3f}); '
                    f'control one group earlier {ctrl:+.3f}; median ramp deficit fill/pre/full '
                    f'{Do[fill].sum():.0f}/{Do[pre].sum():.0f}/{Do[full].sum():.0f} DN, lost {Lboxo - Bo[k]:.0f} DN')
            del R, dQ
        np.save(OUT/f'spill_noise_int_{v}.npy', np.array(res))
        (OUT/f'spill_noise_int_{v}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
