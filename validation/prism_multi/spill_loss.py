"""The charge a box loses when its sources fill, against the state of each source (median ramps, every visit).

Charge moved between pixels cancels in a box sum, so the transit only needs what leaves the box or is not recorded:
  lost_k = Lbox - B_k     B_k the box sum of curve-corrected group differences (every pixel, sources as recorded),
                          Lbox the box light per group from the group differences before its first flag.
Each source j in group difference k is in one state (its clamp C_j measured on the sky in other visits,
saturation_cut.py A, in our level frame; margin M):
  pre     X_k+1 < C - M            approaching the clamp (above the limit, not full)
  fill    X_k < C - M <= X_k+1     reaches the clamp during k
  full    X_k >= C - M             at the clamp the whole group difference
and has a deficit D_j,k = Lhat_j - dQ_j,k (Lhat its light per group from its group differences before the limit).
Fit across boxes and groups:  lost_k = sum_j [lam_s D_j,k + H_s] over the states s (least squares, weights 1/Lbox):
lam_s is the lost fraction per unit of extra deficit, the derivative the transit needs; H_s a fixed amount per source.
  PRISM_ARCHIVE=1 python prism_multi/spill_loss.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/spill_loss.{txt,npz}
"""
from pathlib import Path

import numpy as np

import flow_law as FL
import joint_depletion as JD
import saturation_cut as S
import spill_law2 as S2
import spill_model as SM
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
M = 150.0
STATES = ('pre', 'fill', 'full')
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def clamp_frame(v, vf):
    """per-pixel clamp in our level frame (NaN where no other visit filled it)"""
    R, _ = FL.median_ramp(vf[v])
    _, sb, _ = S.sat_cutout(vf[v][0])
    cm = S.clamp_map('trappist1' if v.startswith('trappist1') else v)
    return cm - sb - R[0] + (R[1] - R[0])


def visit_rows(v, vf):
    X, _ = FL.levels(v, vf)
    Xc = clamp_frame(v, vf)
    dQ = np.diff(S2.resp(X), axis=0)
    FL.LFILL = 5e4
    fl = SM.flagged(X)
    K = dQ.shape[0]
    lit = np.where((X[1] - X[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    nk = (~fl).sum(0)
    Lh = np.where(nk > 0, (dQ*~fl).sum(0)/np.maximum(nk, 1), dQ[0])
    rows = []
    for b in bc:
        f = fl[:, :, b]
        if not f.any():
            continue
        k0 = int(np.argmax(f.any((1, 2))))
        if k0 < 1:
            continue
        B = dQ[:, :, b].sum((1, 2))
        Lbox = B[:k0].mean()
        rr, cc = np.where(f.any(0))
        C = Xc[rr, b[cc]]
        if not np.isfinite(C).all():
            continue
        for k in range(k0, K):
            on = f[k, rr, cc]
            if not on.any():
                continue
            D = (Lh[rr, b[cc]] - dQ[k, rr, b[cc]])*on
            x0, x1 = X[k, rr, b[cc]], X[k + 1, rr, b[cc]]
            st = np.where(x1 < C - M, 0, np.where(x0 < C - M, 1, 2))
            feat = np.zeros(6)
            for s in range(3):
                m = on & (st == s)
                feat[s] += D[m].sum()
                feat[3 + s] += m.sum()
            rows.append(dict(v=v, k=k - k0, lost=Lbox - B[k], Lbox=Lbox, feat=feat, Ls=Lh[rr, b[cc]][on].sum(),
                             pk=X[-1][:, b].max()))
    return rows


def fit(rows, cols):
    A = np.array([r['feat'][cols] for r in rows])
    y = np.array([r['lost'] for r in rows])
    w = 1/np.array([r['Lbox'] for r in rows])
    sw = np.sqrt(w)
    th, *_ = np.linalg.lstsq(A*sw[:, None], y*sw, rcond=None)
    r = (y - A @ th)
    cov = np.linalg.inv((A*w[:, None]).T @ A)*((w*r**2).sum()/max(len(y) - len(th), 1))
    return th, np.sqrt(np.diag(cov)), r


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    vf = FL.visit_files()
    sd = np.load(OUT/'saturation_depth.npz')
    vis = sorted(v for v in vf if v in sd.files and sd[v][4] > 0)
    rows = []
    for v in vis:
        try:
            rr = visit_rows(v, vf)
        except Exception as e:                                       # noqa: BLE001
            print(f'  {v}: skipped ({e})', flush=True)
            continue
        rows += rr
        print(f'  {v}: {len(rr)} box-groups', flush=True)
    held = [r for r in rows if r['v'].startswith(JD.HELD)]
    wasp = [r for r in rows if r['v'] == 'wasp39']
    train = [r for r in rows if not r['v'].startswith(JD.HELD) and r['v'] not in ('wasp39', 'wasp19b')]
    log(f'{len(rows)} box-groups with flagged sources whose clamp is measured in other visits (margin {M:.0f} DN); '
        f'train {len(train)}, held-out TRAPPIST-1 {len(held)}, WASP-39 {len(wasp)}')
    models = {'lam per state': [0, 1, 2], 'lam + fixed amount per state': [0, 1, 2, 3, 4, 5],
              'lam per state + fixed amount per filling source': [0, 1, 2, 4]}
    out = {}
    for name, cols in models.items():
        th, e, _ = fit(train, cols)
        out[name] = (th, cols)
        lab = [f'lam_{s}' for s in STATES] + [f'H_{s}' for s in STATES]
        log(f'\n{name} (train): ' + ', '.join(f'{lab[c]} {t:+.3f}+-{x:.3f}' if c < 3 else f'{lab[c]} {t:+.0f}+-{x:.0f} DN'
                                              for c, t, x in zip(cols, th, e)))
        for k, rs in (('train', train), ('held TRAPPIST-1', held), ('WASP-39', wasp)):
            if not rs:
                continue
            A = np.array([r['feat'][cols] for r in rs])
            y = np.array([r['lost'] for r in rs])
            Lb = np.array([r['Lbox'] for r in rs])
            res = (y - A @ th)/Lb
            log(f'  {k:16s} n {len(rs):4d}: lost/box light rms {np.sqrt(np.mean((y/Lb)**2))*100:5.2f}% -> residual rms '
                f'{np.sqrt(np.mean(res**2))*100:5.2f}%, mean {res.mean()*100:+5.2f}%')
    # the same fit on the held-out visits alone: is the derivative the same?
    for k, rs in (('held TRAPPIST-1', held), ('WASP-39', wasp)):
        if len(rs) > 8:
            th, e, _ = fit(rs, [0, 1, 2, 4])
            log(f'  fitted on {k} alone: ' + ', '.join(f'{n} {t:+.3f}+-{x:.3f}' for n, t, x in
                                                      zip(['lam_pre', 'lam_fill', 'lam_full', 'H_fill'], th, e)))
    np.savez(OUT/'spill_loss.npz', **{n: v[0] for n, v in out.items()})
    (OUT/'spill_loss.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
