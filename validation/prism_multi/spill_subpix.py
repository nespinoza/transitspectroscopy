"""Is the lost fraction one function of counts, once the light that really falls on each full pixel is known?

spill_flag_test.py `cons`: a box loses lam of the light that arrives on its full pixels after they clamp, and that
loss (amplified by the clamp level) is the only thing the transit sees. lam measured per box with the full pixels'
light taken from their own recorded early group differences scatters by +-0.05-0.15. But a pixel's recorded rate is
already short of the light falling on it by what it shares with its neighbours before the fill, and that share follows
where the light sits inside the pixel (60/40 towards the brighter neighbour, prefill-sharing-follows-light-position).
Here the light per pixel comes from where it falls:
  profile   per column, a core + wing profile with a common centre (trace_profile.fit_column, exact pixel integrals)
            fitted to the first group difference (lowest levels, least sharing); the column sum is conserved, so
            true light of pixel p = (profile fraction of p) x (column light per group)
  sub-pixel offset of the light in the full pixel = profile centre - pixel centre
In groups where every source of a box stays clamped all along (settled), on median ramps of every visit:
  lost_k = box light per group (groups before its first flag) - box sum of curve-corrected group differences
  lam_true = lost_k / sum (true light - recorded) of its sources,   lam_rec = the same with their recorded rates
and over whole runs of full columns (box edges exchange charge; a run's edges are few).
  PRISM_ARCHIVE=1 python prism_multi/spill_subpix.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/spill_subpix.{txt,npz}
"""
from pathlib import Path

import numpy as np

import flow_law as FL
import joint_depletion as JD
import spill_flag_test as SF
import spill_law2 as S2
import spill_loss as SPL
import spill_lossfun as SLF
import spill_model as SM
import trace_profile as TP
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
RN = 7.0
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def column_profiles(c0, cols):
    """per column: fraction of the column's light per row (24), centre (row index), widths; from the light of the
    first group difference c0 (24, 512)"""
    W = np.full((24, 512), np.nan)
    par = np.full((512, 5), np.nan)
    r = np.arange(24, dtype=float)
    for cc in cols:
        F = c0[:, cc]
        w = 1/np.sqrt(np.maximum(F, 0) + RN**2)
        p = TP.fit_column(F, w)
        if p is None:
            continue
        c, s1, s2, A1, A2 = p
        model = A1*TP._pix(c, s1, r) + A2*TP._pix(c, s2, r)
        W[:, cc] = model/model.sum()
        par[cc] = p
    return W, par


def visit(v, vf):
    X, _ = FL.levels(v, vf)
    dQ = np.diff(S2.resp(X), axis=0)                                 # light per group difference, curve only
    redist = S2.redistribution(X)
    cM2 = dQ - redist                                                # the current model's charge movement out
    FL.LFILL = 5e4
    fl = SM.flagged(X)
    K = dQ.shape[0]
    lit = np.where((X[1] - X[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    cols = np.unique(bc.ravel())
    W, par = column_profiles(cM2[0], cols)
    Xcl = SPL.clamp_frame(v, vf)
    out = []
    for b in bc:
        f = fl[:, :, b]
        if not f.any():
            continue
        k0 = int(np.argmax(f.any((1, 2))))
        if k0 < 1 or not np.isfinite(W[:, b]).all():
            continue
        src = f.any(0)
        rr, cc = np.where(src)
        kf = np.argmax(f[:, rr, cc], 0)
        B = dQ[:, :, b].sum((1, 2))
        Lbox = B[:k0].mean()
        Fcol = dQ[:k0][:, :, b].sum(1).mean(0)                           # column light per group (3,)
        Ltrue = W[rr, b[cc]]*Fcol[cc]
        Lrec = np.array([dQ[:max(j, 1), r_, b[c_]].mean() for r_, c_, j in zip(rr, cc, kf)])
        LM2 = np.array([cM2[:max(j, 1), r_, b[c_]].mean() for r_, c_, j in zip(rr, cc, kf)])
        Xo = X[:, rr, b[cc]]
        for k in range(k0, K):
            on = kf <= k
            fill, pre, full = SF.source_states(Xo, Lrec, kf, on, k)
            if not full.any() or fill.any() or pre.any():
                continue
            q = dQ[k, rr, b[cc]]
            lost = Lbox - B[k]
            ov_true = (Ltrue - q)[full].sum()
            ov_rec = (Lrec - q)[full].sum()
            ov_m2 = (LM2 - q)[full].sum()
            # receivers: the brighter / fainter row neighbour of each source, level at the middle of k, and their
            # light per group from the groups before the first flag (geometry: how much light falls next to the source)
            lev, nbr = [], []
            for r_, c_ in zip(rr[full], cc[full]):
                for dr in (-1, 1):
                    if 0 <= r_ + dr < 24 and not f[:, r_ + dr, c_].any():
                        lev.append(0.5*(X[k, r_ + dr, b[c_]] + X[k + 1, r_ + dr, b[c_]]))
                        nbr.append(dQ[:k0, r_ + dr, b[c_]].mean())
            # light arrived on the full pixels since they clamped, at the middle of k (profile light; clamp from the sky)
            xm = []
            for r_, c_, Lt in zip(rr[full], cc[full], Ltrue[full]):
                C = Xcl[r_, b[c_]]
                C = C if np.isfinite(C) else X[:, r_, b[c_]].max() + 150
                th = SLF.clamp_arrival(X[:, r_, b[c_]], C, Lt)
                xm.append(Lt*(k + 1.5) - th)
            # groups since the sources settled (0 = first settled group)
            since = 0
            for kk in range(k - 1, k0 - 1, -1):
                fl_, pr_, fu_ = SF.source_states(Xo, Lrec, kf, kf <= kk, kk)
                if fu_[full].all():
                    since += 1
                else:
                    break
            off = par[b[cc[full]], 0] - rr[full]                         # profile centre - full pixel's row
            m2, edge, s1, wing = [], [], [], []
            for r_, c_ in zip(rr[full], cc[full]):
                c, a1, a2, A1, A2 = par[b[c_]]
                y = np.linspace(r_ - 0.5, r_ + 0.5, 201)
                I = A1*TP._dens(c, a1, y) + A2*TP._dens(c, a2, y)
                m2.append(((y - r_)**2*I).sum()/I.sum())                   # 1/12 for light spread evenly
                edge.append(I[(np.abs(y - r_) > 0.4)].sum()/I.sum())        # light within 0.1 px of the row edges
                s1.append(a1)
                wing.append(A2/(A1 + A2))
            ng = sum(1 for d in (-3, 3) if any(abs(int(b[0]) + d - r['b0']) == 0 and r['k'] == k for r in out))
            out.append(dict(v=v, b0=int(b[0]), k=k, lost=lost, Lbox=Lbox, ov_true=ov_true, ov_rec=ov_rec,
                            ov_m2=ov_m2, nfull=int(full.sum()), nrows=len(np.unique(rr[full])),
                            rec_lev=float(np.mean(lev)) if lev else np.nan, off=float(np.mean(off)),
                            share=float((Lrec/Ltrue)[full].mean()), shareM2=float((LM2/Ltrue)[full].mean()),
                            m2=float(np.mean(m2)), edge=float(np.mean(edge)), s1=float(np.mean(s1)),
                            wing=float(np.mean(wing)), srcL=float(Ltrue[full].mean()),
                            nbr_ratio=float(np.sum(nbr)/max(Lrec[full].sum(), 1)/2) if nbr else np.nan,
                            since=since, xmid=float(np.average(xm, weights=Ltrue[full])) if xm else np.nan,
                            xmid_L=float(np.average(np.array(xm)/Ltrue[full], weights=Ltrue[full])) if xm else np.nan))
    # whole runs: consecutive boxes with settled groups in the same k, summed
    return out


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    vf = FL.visit_files()
    sd = np.load(OUT/'saturation_depth.npz')
    vis = sorted(v for v in vf if v in sd.files and sd[v][4] > 0)
    rows = []
    for v in vis:
        try:
            rr = visit(v, vf)
        except Exception as e:                                       # noqa: BLE001
            print(f'  {v}: skipped ({e})', flush=True)
            continue
        rows += rr
        if rr:
            print(f'  {v}: {len(rr)} settled box-groups; lam_rec ' + ' '.join(f'{r["lost"]/r["ov_rec"]:.3f}' for r in rr)
                  + ' | lam_true ' + ' '.join(f'{r["lost"]/r["ov_true"]:.3f}' for r in rr), flush=True)
    a = {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ('v',)}
    vv = np.array([r['v'] for r in rows])
    lam = {'recorded rate': a['lost']/a['ov_rec'], 'model-corrected rate (M2)': a['lost']/a['ov_m2'],
           'light from the profile': a['lost']/a['ov_true']}
    one = a['nrows'] == 1
    log(f'{len(rows)} settled box-groups (every source clamped all group) in {len(set(vv))} visits; one full row: '
        f'{one.sum()}')
    log('\n=== lost fraction of the light arriving on clamped pixels, by the light assumed on them')
    for name, x in lam.items():
        for lab, m in (('one full row', one), ('two or more', ~one)):
            y = x[m & np.isfinite(x)]
            if len(y) < 3:
                continue
            log(f'  {name:28s} {lab:13s} n {len(y):3d}: median {np.median(y):.3f}, robust scatter '
                f'{1.4826*np.median(np.abs(y - np.median(y))):.3f}, p10-p90 {np.percentile(y, 10):.3f}-'
                f'{np.percentile(y, 90):.3f}')
    log('\n=== recorded rate / profile light of the clamped pixels (the share lost before the fill), vs where the light '
        'sits in the pixel')
    for lo, hi in ((-0.5, -0.25), (-0.25, -0.1), (-0.1, 0.1), (0.1, 0.25), (0.25, 0.5)):
        m = one & (a['off'] >= lo) & (a['off'] < hi)
        if m.sum() < 3:
            continue
        log(f'  offset {lo:+.2f}..{hi:+.2f} px: n {m.sum():3d}  recorded/true {np.median(a["share"][m]):.3f}  '
            f'M2/true {np.median(a["shareM2"][m]):.3f}  lam_rec {np.median(lam["recorded rate"][m]):.3f}  '
            f'lam_true {np.median(lam["light from the profile"][m]):.3f}')
    log('\n=== lost fraction vs counts of the receiving row neighbours (one full row)')
    for lo, hi in ((0, 20e3), (20e3, 30e3), (30e3, 40e3), (40e3, 50e3), (50e3, 70e3)):
        m = one & (a['rec_lev'] >= lo) & (a['rec_lev'] < hi)
        if m.sum() < 3:
            continue
        log(f'  receivers {lo/1e3:.0f}-{hi/1e3:.0f} kDN: n {m.sum():3d}  lam_rec {np.median(lam["recorded rate"][m]):.3f}  '
            f'lam_M2 {np.median(lam["model-corrected rate (M2)"][m]):.3f}  lam_true '
            f'{np.median(lam["light from the profile"][m]):.3f}')
    # run position: a box is interior when the boxes on both sides have settled sources in the same group
    key = {(v_, b0, k): 1 for v_, b0, k in zip(vv, a['b0'], a['k'])}
    a['interior'] = np.array([int((v_, b0 - 3, k) in key and (v_, b0 + 3, k) in key)
                              for v_, b0, k in zip(vv, a['b0'], a['k'])])
    lt = lam['light from the profile']
    m = one & np.isfinite(lt)
    log('\n=== what the lost fraction (profile light, one full row) follows: rank correlation over box-groups')
    from scipy.stats import spearmanr
    for f_, lab in (('m2', 'spread of light inside the full pixel <(y-yc)^2>'), ('edge', 'light within 0.1 px of its row edges'),
                    ('off', 'offset of the light from the pixel centre'), ('s1', 'profile core width'),
                    ('wing', 'profile wing fraction'), ('rec_lev', 'counts of the row neighbours'),
                    ('srcL', 'light on the full pixel'), ('interior', 'interior of a run (1) / run edge (0)')):
        r_, pv = spearmanr(a[f_][m], lt[m])
        log(f'  {lab:52s} r {r_:+.2f} (p {pv:.1e})')
    for it in (0, 1):
        mm = m & (a['interior'] == it)
        if mm.sum() > 2:
            log(f'  run {"interior" if it else "edge    "}: n {mm.sum():3d} lam_true median {np.median(lt[mm]):.3f}, robust '
                f'scatter {1.4826*np.median(np.abs(lt[mm] - np.median(lt[mm]))):.3f}')
    # linear model lam = a + b (m2 - 1/12)*12 + c (rec - 25k)/10k (+ interior): how much scatter is left
    A = np.column_stack([np.ones(m.sum()), (a['m2'][m] - 1/12)*12, (a['rec_lev'][m] - 25e3)/1e4, a['interior'][m]])
    for cols_, lab in (([0], 'constant'), ([0, 1], '+ spread inside the pixel'), ([0, 2], '+ neighbour counts'),
                       ([0, 1, 2], '+ both'), ([0, 1, 2, 3], '+ both + run interior')):
        th, *_ = np.linalg.lstsq(A[:, cols_], lt[m], rcond=None)
        res = lt[m] - A[:, cols_] @ th
        log(f'  lam_true = {lab:28s}: residual robust scatter {1.4826*np.median(np.abs(res - np.median(res))):.3f}, rms '
            f'{np.sqrt(np.mean(res**2)):.3f}; coefficients ' + ' '.join(f'{x:+.3f}' for x in th))
    np.savez(OUT/'spill_subpix.npz', v=vv, **a)
    (OUT/'spill_subpix.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
