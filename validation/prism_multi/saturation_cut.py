"""Where should a saturation reference cut PRISM SUB512 ramps, and do the neighbours of a pixel above it need flags?

A. Fill levels measured on the sky. In every visit's median ramp, a pixel is full from the group difference in which
   its new charge drops below half its first one (level > 25 kDN; fill_onset.validity_filled). Its clamp level, in our
   levels (superbias- and reset-subtracted) and in raw DN (+ superbias), compared with the CRDS saturation file
   (read here directly: the fetch scripts stored an empty cut-out because the file starts at row 895, not row 1).
B. Pipeline-like transit test. As calwebb would: each pixel's rate is the mean of its response-corrected group
   differences whose end level (own pixel, median ramp) is below the cut; a 3-column box's flux is the sum of its
   pixels' rates. 'own' flags only the pixel; 'grow' also flags its 8 neighbours from the same group
   (n_pix_grow_sat = 1). The depth of every box at cut L minus its depth at cut 25 kDN (all pixels below any
   fill), fitted on the difference series so the shared noise cancels, is the bias a cut at L lets in.
   TRAPPIST-1 (5 visits) and WASP-39, boxes whose peak passes 30 kDN; responses: raw, curve fitted to 50 kDN.
  python prism_multi/saturation_cut.py [A] [B]   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/saturation_cut.txt, .npz; prism_multi/doc/model_overview/saturation_cut_*.png
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from astropy.io import fits                                            # noqa: E402
from scipy.ndimage import median_filter                                # noqa: E402

import flow_law as FL                                                  # noqa: E402
import transit_test_bestmodel as TB                                    # noqa: E402

OUT, DOC = TB.OUT, Path('prism_multi/doc/model_overview')
CRDS = Path.home()/'crds_cache/references/jwst/nirspec'
CUR = np.load(OUT/'fill_onset_filled.npz')['50000|+ onset rows + cols|train'][:6]
RESP = {'raw': lambda X: X, 'curve<50': lambda X: X*(1 + TB.curve(CUR, X))}
CUTS = np.array([25, 30, 34, 38, 41, 44, 47, 50, 53, 56, 60, 70])*1e3
REF = 0
lines = []
TAG = ''.join('_' + a for a in sys.argv[1:] if a not in ('A', 'B', 'C', 'D', 'E'))


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def sat_cutout(f):
    z = np.load(f, allow_pickle=True)
    h = json.loads(str(z['header']))
    name = json.loads(str(z['references']))['saturation']
    hs = fits.open(CRDS/name)
    r0 = int(h['SUBSTRT2']) - int(hs[0].header['SUBSTRT2'])
    c0 = int(h['SUBSTRT1']) - int(hs[0].header['SUBSTRT1'])
    sat = hs['SCI'].data[r0:r0 + 32, c0:c0 + 512].astype(float)
    return sat[FL.RW], z['superbias'][FL.RW].astype(float), name


def full_mask(X):
    dX = np.diff(X, axis=0)
    return np.cumsum((dX < 0.5*np.maximum(dX[:1], 1)) & (X[:-1] > 25e3), axis=0) > 0


def part_a():
    vf = FL.visit_files()
    rec, top = [], []
    log('=== A. fill levels on the sky (median ramps, rows 4-27) ===')
    log('visit                   full px   clamp level (ours) kDN p5/50/95   raw DN p5/50/95      CRDS sat - raw clamp'
        ' DN p50   brightest never-full pixel kDN')
    for vi, v in enumerate(sorted(vf)):
        R, _ = FL.median_ramp(vf[v])
        X = FL.bad_fix(R - R[:1] + (R[1] - R[0]))
        sat, sb, name = sat_cutout(vf[v][0])
        full = full_mask(X).any(0)
        full[:, FL.HOT] = False
        full[:, :16] = full[:, 500:] = False
        Xc, Rc = X.max(0), (R + sb[None]).max(0)
        nf = np.where(~full, X.max(0), 0)
        nf[:, :16] = nf[:, 500:] = 0
        top.append(nf.max())
        r, c = np.where(full)
        if len(r):
            rec.append(np.column_stack([np.full(len(r), vi), r, c, Xc[r, c], Rc[r, c], sat[r, c]]))
            log(f'{v:22s} {len(r):6d}   ' + '/'.join(f'{x/1e3:5.1f}' for x in np.percentile(Xc[r, c], [5, 50, 95]))
                + '        ' + '/'.join(f'{x:5.0f}' for x in np.percentile(Rc[r, c], [5, 50, 95]))
                + f'     {np.median(sat[r, c] - Rc[r, c]):+6.0f}    {nf.max()/1e3:5.1f}   ({name[-9:-5]})')
        else:
            log(f'{v:22s}      0   {"":40s}{"":28s}{nf.max()/1e3:5.1f}')
    A = np.concatenate(rec)
    np.savez(OUT/'saturation_cut_A.npz', A=A, vis=np.array(sorted(vf)), top=np.array(top))
    vis = sorted(vf)
    # the same detector pixel seen full in several visits (TRAPPIST-1 o001-o104 share the pointing)
    key = {}
    for vi, r, c, xc, rc, s in A:
        key.setdefault((int(r), int(c)), []).append((vis[int(vi)], xc, rc))
    rep = [np.array([x[1] for x in val]) for val in key.values() if len({x[0] for x in val}) >= 3]
    if rep:
        sd = np.array([a.std() for a in rep])
        log(f'\n{len(rep)} pixels full in >= 3 visits: clamp level (ours) scatter between visits, median '
            f'{np.median(sd):.0f} DN, p90 {np.percentile(sd, 90):.0f} DN')
    log(f'all full pixels: clamp level (ours) p1/p5/p50 = '
        + '/'.join(f'{x/1e3:.1f}' for x in np.percentile(A[:, 3], [1, 5, 50])) + ' kDN; raw DN p1/p5/p50 = '
        + '/'.join(f'{x:.0f}' for x in np.percentile(A[:, 4], [1, 5, 50])) + '; CRDS sat at those pixels p50 '
        + f'{np.median(A[:, 5]):.0f}')

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    cm = plt.get_cmap('tab20')
    for vi in np.unique(A[:, 0]).astype(int):
        m = A[:, 0] == vi
        axs[0].hist(A[m, 3]/1e3, bins=np.arange(30, 62, 0.5), histtype='step', lw=1.4, color=cm(vi % 20),
                    label=f'{vis[vi]} ({m.sum()})')
        axs[1].scatter(A[m, 4], A[m, 5] - A[m, 4], s=6, color=cm(vi % 20))
    axs[0].set_xlabel('clamp level of full pixels, our levels (kDN)')
    axs[0].set_ylabel('pixels')
    axs[0].legend(fontsize=6.5)
    axs[1].axhline(0, color='k', lw=0.6)
    axs[1].set_xlabel('clamp level, raw DN (level + superbias)')
    axs[1].set_ylabel('CRDS saturation - raw clamp (DN)')
    axs[1].set_title('positive: CRDS flags later than the pixel fills', fontsize=9)
    fig.tight_layout()
    fig.savefig(DOC/'saturation_cut_fill_levels.png', dpi=120)


def pixel_rates(dY, n):
    """dY (nb, K, nr, nc); n (nr, nc) group differences kept (>= 1): mean over the first n."""
    keep = (np.arange(dY.shape[1])[:, None, None] < n[None])
    return (dY*keep[None]).sum(1)/n[None]


def grow(n):
    out = n.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out = np.minimum(out, FL.shift(n, dr, dc))
    return out


def part_b():
    vf = FL.visit_files()
    res = {}
    for v in TB.VISITS:
        Xmed, _ = FL.levels(v, vf)
        bad = TB.bad_mask(Xmed)
        lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
        bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
        K = Xmed.shape[0] - 1
        Xe = Xmed[1:]                                                   # end level of each group difference
        nkeep = {}
        for L in CUTS:
            n = np.maximum(np.cumprod(Xe < L, axis=0).sum(0), 1)
            nkeep[('own', L)] = n
            nkeep[('grow', L)] = np.maximum(grow(n), 1)
        pk = Xmed[-1][:, bc].max((0, 2))                                # box peak at the last read
        F = {(r, s, L): [] for r in RESP for s in ('own', 'grow') for L in CUTS}
        tt = []
        for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
            z = np.load(f)
            R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
            R = R[TB.SKIP:] if i == 0 else R
            X = TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None])
            del R
            for r, fn in RESP.items():
                dY = np.diff(fn(X), axis=1)
                for (s, L), n in nkeep.items():
                    F[(r, s, L)].append(pixel_rates(dY, n).sum(1)[:, bc].sum(-1))     # (nb, B)
                del dY
            tt.append(z['mid_time'][TB.SKIP:] if i == 0 else z['mid_time'])
            del X
        t = np.concatenate(tt)
        t = (t - t[0])*24
        F = {k: np.concatenate(a) for k, a in F.items()}
        low = pk < 25e3
        white = F[('curve<50', 'own', CUTS[-1])][:, low].sum(1)
        intr = TB.transit_flags(t, white)
        s = median_filter(white, 7, mode='nearest')
        base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
        shape = 1 - s/base
        shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
        D0 = np.median(shape[intr])
        shape /= D0
        A = np.stack([np.ones_like(t), t - t.mean(), shape], -1)
        P = np.linalg.pinv(A)
        hi = np.where(pk > 30e3)[0]
        for r in RESP:
            for sch in ('own', 'grow'):
                ref = F[(r, sch, CUTS[REF])][:, hi]
                ref = ref/ref.mean(0)
                for L in CUTS:
                    y = F[(r, sch, L)][:, hi]
                    y = y/y.mean(0) - ref                               # difference series: shared noise cancels
                    p = P @ y
                    e = y - A @ p
                    err = np.sqrt(np.diag(np.linalg.inv(A.T @ A))[2]*(e**2).sum(0)/(len(t) - 3))
                    res[(v, r, sch, L)] = (-p[2], err, pk[hi])
        log(f'{v}: {len(hi)} boxes pass 30 kDN (peaks {pk[hi].min()/1e3:.0f}-{pk[hi].max()/1e3:.0f} kDN), depth '
            f'{D0*1e6:.0f} ppm (white light of the low boxes), {intr.sum()} in-transit blocks of {len(t)}')
    return res


def report_b(res):
    vis = sorted({k[0] for k in res})
    groups = {'TRAPPIST-1 (5 visits)': [v for v in vis if v.startswith('trappist1')], 'WASP-39': ['wasp39']}
    log('\n=== B. depth at cut L minus depth at cut 25 kDN, pooled over the boxes that pass 30 kDN (ppm) ===')
    out = {}
    for r in RESP:
        for sch in ('own', 'grow'):
            for gname, vv in groups.items():
                row = []
                for L in CUTS:
                    d = np.concatenate([res[(v, r, sch, L)][0] for v in vv])
                    e = np.concatenate([res[(v, r, sch, L)][1] for v in vv])
                    ok = e > 0
                    w = 1/e[ok]**2
                    mu, se = (d[ok]*w).sum()/w.sum(), 1/np.sqrt(w.sum())
                    chi = (((d[ok] - mu)/e[ok])**2).sum()
                    row.append((mu, se, chi, ok.sum()))
                out[(r, sch, gname)] = np.array(row)
                log(f'{r:9s} {sch:4s} {gname:22s} ' + ' '.join(
                    f'{L/1e3:.0f}k:{m*1e6:+5.0f}+-{s*1e6:2.0f}' for L, (m, s, _, _) in zip(CUTS[1:], row[1:])))
    np.savez(OUT/f'saturation_cut_B{TAG}.npz', **{f'{r}|{s}|{g}': a for (r, s, g), a in out.items()}, cuts=CUTS)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, gname in zip(axs, groups):
        for r, ls in (('raw', ':'), ('curve<50', '-')):
            for sch, col in (('own', '#1f4e9c'), ('grow', '#e07b39')):
                a = out[(r, sch, gname)]
                ax.errorbar(CUTS/1e3 + (0.25 if sch == 'grow' else 0), a[:, 0]*1e6, a[:, 1]*1e6, ls=ls, marker='o',
                            ms=4, color=col, label=f'{r}, flag {sch}')
        ax.axhspan(-20, 20, color='0.9', zorder=0)
        ax.axhspan(-10, 10, color='0.8', zorder=0)
        ax.axhline(0, color='k', lw=0.6)
        ax.set_title(gname, fontsize=10)
        ax.set_xlabel('saturation cut on each pixel\'s own level (kDN, our levels)')
    axs[0].set_ylabel('depth(cut) - depth(25 kDN), boxes > 30 kDN (ppm)')
    axs[0].set_ylim(-300, 300)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOC/f'saturation_cut_transit{TAG}.png', dpi=120)


TH = np.load(OUT/'fill_onset_filled.npz')['50000|+ onset rows + cols|train']
CUTS_C = np.array([25, 30, 34, 38, 41, 44, 47, 50, 53])*1e3


def redistribution(X):
    """Model charge moved into each pixel per group difference (wells, coupling, spill onset; no curve), (K, nr, nc),
    for a ramp of levels X (ng, nr, nc), with the light profiled on group differences valid at 50 kDN."""
    import fill_onset as FO
    FL.LFILL, FL.validity = 50e3, FO.validity_filled
    ok, F = FL.validity(X, 6)
    _, cols = FO.raw_columns(dict(X=X, F=F, ok=ok))
    return np.nan_to_num(sum(TH[j]*cols[j] for j in range(SL_NCUR, len(TH)) if TH[j] != 0))


SL_NCUR = 6
PER_K = 'perk' in sys.argv


def part_c():
    """As part B, with the model's charge movement removed before the pixel rates ('unspill'), and a third flag
    scheme 'box' (every pixel of the box stops where the box's first pixel passes the cut: conserving)."""
    vf = FL.visit_files()
    res = {}
    resp = RESP['curve<50']
    for v in TB.VISITS:
        Xmed, _ = FL.levels(v, vf)
        bad = TB.bad_mask(Xmed)
        lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
        bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
        Xe = Xmed[1:]
        nkeep = {}
        for L in CUTS_C:
            n = np.maximum(np.cumprod(Xe < L, axis=0).sum(0), 1)
            nkeep[('own', L)] = n
            nkeep[('grow', L)] = np.maximum(grow(n), 1)
            nb_ = np.repeat(n[:, bc].min((0, 2))[:, None], 3, 1)         # (B, 3): box minimum
            nbox = n.copy()
            nbox[:, bc.ravel()] = nb_.ravel()[None]
            nkeep[('box', L)] = nbox
        pk = Xmed[-1][:, bc].max((0, 2))
        XX, tt = [], []
        for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
            z = np.load(f)
            R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
            R = R[TB.SKIP:] if i == 0 else R
            XX.append(TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None]).astype(np.float32))
            tt.append(z['mid_time'][TB.SKIP:] if i == 0 else z['mid_time'])
            del R
        X = np.concatenate(XX)
        del XX
        t = np.concatenate(tt)
        t = (t - t[0])*24
        dY = np.diff(resp(X), axis=1)
        low = pk < 25e3
        white = dY.sum((1, 2))[:, bc[low].ravel()].sum(1)
        intr = TB.transit_flags(t, white)
        s = median_filter(white, 7, mode='nearest')
        base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
        shape = 1 - s/base
        shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
        shape /= np.median(shape[intr])
        deep = shape > 0.8
        Xin, Xout = np.median(X[deep], 0).astype(float), np.median(X[~intr], 0).astype(float)
        cin, cout = redistribution(Xin), redistribution(Xout)
        sin = shape[deep].mean()
        del X
        A = np.stack([np.ones_like(t), t - t.mean(), shape], -1)
        P = np.linalg.pinv(A)
        Ainv = np.linalg.inv(A.T @ A)[2, 2]
        hi = np.where(pk > 30e3)[0]
        for corr in ('curve', 'curve+unspill'):
            if corr == 'curve+unspill':
                dY -= (cout[None] + (shape/sin)[:, None, None, None]*(cin - cout)[None]).astype(np.float32)
            Fb = {}
            for (sch, L), n in nkeep.items():
                Fb[(sch, L)] = pixel_rates(dY, n).sum(1)[:, bc].sum(-1)[:, hi]
            for sch in ('own', 'grow', 'box'):
                ref = Fb[(sch, CUTS_C[0])]
                ref = ref/ref.mean(0)
                for L in CUTS_C:
                    y = Fb[(sch, L)]
                    y = y/y.mean(0) - ref
                    p = P @ y
                    e = y - A @ p
                    res[(v, corr, sch, L)] = (-p[2], np.sqrt(Ainv*(e**2).sum(0)/(len(t) - 3)), pk[hi])
        log(f'{v}: {len(hi)} boxes > 30 kDN; redistribution into the peak rows, out of transit, '
            f'{np.abs(cout).sum()/np.abs(np.diff(Xout, axis=0)).sum()*100:.2f}% of the charge')
        del dY
    return res


def report_c(res):
    vis = sorted({k[0] for k in res})
    groups = {'TRAPPIST-1 (5 visits)': [v for v in vis if v.startswith('trappist1')], 'WASP-39': ['wasp39']}
    log('\n=== C. depth(cut) - depth(25 kDN), boxes > 30 kDN (ppm): curve only vs curve + model charge movement '
        'removed; flags on own pixel / 3x3 / whole box ===')
    out = {}
    for corr in ('curve', 'curve+unspill'):
        for sch in ('own', 'grow', 'box'):
            for gname, vv in groups.items():
                row = []
                for L in CUTS_C:
                    d = np.concatenate([res[(v, corr, sch, L)][0] for v in vv])
                    e = np.concatenate([res[(v, corr, sch, L)][1] for v in vv])
                    ok = e > 0
                    if not ok.any():
                        row.append((0, 0, 0, 0))
                        continue
                    w = 1/e[ok]**2
                    mu = (d[ok]*w).sum()/w.sum()
                    row.append((mu, 1/np.sqrt(w.sum()), (((d[ok] - mu)/e[ok])**2).sum(), ok.sum()))
                out[(corr, sch, gname)] = np.array(row)
                log(f'{corr:14s} {sch:4s} {gname:22s} ' + ' '.join(
                    f'{L/1e3:.0f}k:{m*1e6:+5.0f}+-{s*1e6:2.0f}' for L, (m, s, _, _) in zip(CUTS_C[1:], row[1:])))
    np.savez(OUT/'saturation_cut_C.npz', **{f'{c}|{s}|{g}': a for (c, s, g), a in out.items()}, cuts=CUTS_C)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, gname in zip(axs, groups):
        for corr, ls in (('curve', ':'), ('curve+unspill', '-')):
            for i, (sch, col) in enumerate((('own', '#1f4e9c'), ('grow', '#e07b39'), ('box', '#2ca25f'))):
                a = out[(corr, sch, gname)]
                ax.errorbar(CUTS_C/1e3 + 0.2*i, a[:, 0]*1e6, a[:, 1]*1e6, ls=ls, marker='o', ms=4, color=col,
                            label=f'{corr}, flag {sch}')
        ax.axhspan(-20, 20, color='0.9', zorder=0)
        ax.axhspan(-10, 10, color='0.8', zorder=0)
        ax.axhline(0, color='k', lw=0.6)
        ax.set_title(gname, fontsize=10)
        ax.set_xlabel('cut on each pixel\'s own level (kDN, our levels)')
    axs[0].set_ylabel('depth(cut) - depth(25 kDN), boxes > 30 kDN (ppm)')
    axs[0].set_ylim(-400, 400)
    axs[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(DOC/'saturation_cut_unspill.png', dpi=120)


def part_d():
    """Pixel depths across the trace. In each column of a box > 30 kDN, every pixel's depth from the same group
    differences (those ending below 45 kDN at the column peak), against its row offset from the peak. Charge
    moving towards or away from the peak makes the depth depend on the row; a correct correction makes it flat
    (TRAPPIST-1: no atmosphere signal across ~7 rows of one column = one wavelength)."""
    vf = FL.visit_files()
    resp = RESP['curve<50']
    out = {}
    for v in TB.VISITS:
        Xmed, _ = FL.levels(v, vf)
        bad = TB.bad_mask(Xmed)
        pkrow = np.argmax(np.where((np.arange(24) >= 3)[:, None] & (np.arange(24) <= 20)[:, None],
                                   Xmed[-1], 0), axis=0)
        colpk = Xmed[-1].max(0)
        cols = np.where((colpk > 30e3) & (np.arange(512) >= 16) & (np.arange(512) <= 500))[0]
        cols = cols[~np.isin(cols, np.r_[FL.HOT - 1, FL.HOT, FL.HOT + 1])]
        nk = np.maximum(np.cumprod(Xmed[1:].max(1) < 45e3, axis=0).sum(0), 1)          # per column
        XX, tt = [], []
        for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
            z = np.load(f)
            R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
            R = R[TB.SKIP:] if i == 0 else R
            XX.append(TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None]).astype(np.float32))
            tt.append(z['mid_time'][TB.SKIP:] if i == 0 else z['mid_time'])
            del R
        X = np.concatenate(XX)
        del XX
        t = np.concatenate(tt)
        t = (t - t[0])*24
        dY = np.diff(resp(X), axis=1)
        white = dY[:, :, :, colpk < 20e3].sum((1, 2, 3))
        intr = TB.transit_flags(t, white)
        s = median_filter(white, 7, mode='nearest')
        base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
        shape = 1 - s/base
        shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
        shape /= np.median(shape[intr])
        deep = shape > 0.8
        Xin, Xout = np.median(X[deep], 0).astype(float), np.median(X[~intr], 0).astype(float)
        cin, cout = redistribution(Xin), redistribution(Xout)
        sin = shape[deep].mean()
        del X
        prof = dY[:, 0][:, :, cols]                                                     # first group difference
        rr_ = np.arange(24)[None, :, None] - pkrow[cols][None, None]
        win = np.abs(rr_) <= 4
        w_ = np.where(win, prof, 0)
        ycen = (w_*rr_).sum(1)/w_.sum(1)                                                # (nb, ncols)
        ywid = (w_*rr_**2).sum(1)/w_.sum(1) - ycen**2
        dyc, dwc = ycen.mean(1) - ycen.mean(), ywid.mean(1) - ywid.mean()
        log(f'{v}: trace row centroid rms {dyc.std()*1e3:.1f} mpix, in-out {(dyc[deep].mean() - dyc[~intr].mean())*1e3:+.2f}'
            f' mpix; width in-out {(dwc[deep].mean() - dwc[~intr].mean())*1e3:+.2f} mpix^2')
        A = np.stack([np.ones_like(t), t - t.mean(), shape, dyc, dyc**2, dwc], -1)
        P = np.linalg.pinv(A)
        offs = np.arange(-4, 5)
        for corr in ('curve', 'curve+unspill'):
            if corr == 'curve+unspill':
                dY -= (cout[None] + (shape/sin)[:, None, None, None]*(cin - cout)[None]).astype(np.float32)
            keep = np.arange(dY.shape[1])[:, None] < nk[None]                              # (K, nc)
            rates = {'all': (dY*keep[None, :, None]).sum(1)/nk[None, None]}                # (nb, nr, nc)
            if PER_K:
                rates.update({f'k{k + 1}': dY[:, k] for k in range(dY.shape[1])})
            for kname, rate in rates.items():
                ck = cols if kname == 'all' else cols[nk[cols] > int(kname[1:]) - 1]
                D = np.full((len(offs), len(ck)), np.nan)
                for j, c in enumerate(ck):
                    rr = pkrow[c] + offs
                    y = rate[:, rr, c]/rate[:, rr, c].mean(0)
                    D[:, j] = -(P @ y)[2]
                colD = -(P @ (rate[:, :, ck].sum(1)/rate[:, :, ck].sum(1).mean(0)))[2]
                out[(v, corr if kname == 'all' else f'{corr} {kname}')] = (D - colD[None], ck)
        log(f'{v}: {len(cols)} columns > 30 kDN; pixel depth - column depth (ppm) by row from the peak '
            + ' '.join(f'{o:+d}' for o in offs))
        for key in [k for k in out if k[0] == v]:
            d = out[key][0]
            log(f'   {key[1]:18s} ' + ' '.join(f'{x*1e6:+6.0f}' for x in np.nanmedian(d, 1)) + f'   ({d.shape[1]} cols)')
        del dY
    np.savez(OUT/f'saturation_cut_D{TAG}.npz', **{f'{v}|{c}': a[0] for (v, c), a in out.items()})


MARGINS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12])*1e3
CLAMP_DEFAULT = 62.3e3


def clamp_map(exclude):
    """Per-pixel raw clamp (rows FL.RW, 512 columns) from part A's full pixels in all visits except those whose name
    starts with `exclude`; median over visits; NaN where no other visit filled the pixel."""
    z = np.load(OUT/'saturation_cut_A.npz')
    A, vis = z['A'], list(z['vis'])
    m = np.array([not vis[int(i)].startswith(exclude) for i in A[:, 0]])
    cm = np.full((len(FL.RW), 512), np.nan)
    acc = {}
    for _, r, c, _, rc, _ in A[m]:
        acc.setdefault((int(r), int(c)), []).append(rc)
    for (r, c), vals in acc.items():
        cm[r, c] = np.median(vals)
    return cm


def part_e():
    """The reference-file test. Each pixel's limit in raw DN = its clamp (measured in other visits; 62.3 kDN where
    none filled it) minus a margin; a read at or above the limit flags the pixel from that group on. Depth bias
    against margin 12 kDN, for flags on the pixel / 3x3 / box, with the curve and curve + model redistribution."""
    vf = FL.visit_files()
    resp = RESP['curve<50']
    res = {}
    for v in TB.VISITS:
        Xmed, _ = FL.levels(v, vf)
        R, _ = FL.median_ramp(vf[v])
        _, sb, _ = sat_cutout(vf[v][0])
        raw = R + sb[None]                                              # raw DN per read (median ramp, no bg)
        cm = clamp_map('trappist1' if v.startswith('trappist1') else v)
        known = np.isfinite(cm)
        cm = np.where(known, cm, CLAMP_DEFAULT)
        bad = TB.bad_mask(Xmed)
        lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
        bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
        pk = Xmed[-1][:, bc].max((0, 2))
        hi = np.where(pk > 30e3)[0]
        near = (raw.max(0) > cm - 8e3)
        log(f'{v}: pixels within 8 kDN of their clamp: {near.sum()}, of which clamp measured in other visits '
            f'{(near & known).sum()}')
        nkeep = {}
        for mg in MARGINS:
            n = np.maximum(np.cumprod(raw[1:] < (cm - mg)[None], axis=0).sum(0), 1)
            nkeep[('own', mg)] = n
            nkeep[('grow', mg)] = np.maximum(grow(n), 1)
            nbox = n.copy()
            nbox[:, bc.ravel()] = np.repeat(n[:, bc].min((0, 2))[:, None], 3, 1).ravel()[None]
            nkeep[('box', mg)] = nbox
        XX, tt = [], []
        for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
            z = np.load(f)
            Rb = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
            Rb = Rb[TB.SKIP:] if i == 0 else Rb
            XX.append(TB.fix(Rb - Rb[:, :1] + (Rb[:, 1:2] - Rb[:, :1]), bad[None, None]).astype(np.float32))
            tt.append(z['mid_time'][TB.SKIP:] if i == 0 else z['mid_time'])
            del Rb
        X = np.concatenate(XX)
        del XX
        t = np.concatenate(tt)
        t = (t - t[0])*24
        dY = np.diff(resp(X), axis=1)
        white = dY.sum((1, 2))[:, bc[pk < 25e3].ravel()].sum(1)
        intr = TB.transit_flags(t, white)
        s = median_filter(white, 7, mode='nearest')
        base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
        shape = 1 - s/base
        shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
        shape /= np.median(shape[intr])
        deep = shape > 0.8
        cin = redistribution(np.median(X[deep], 0).astype(float))
        cout = redistribution(np.median(X[~intr], 0).astype(float))
        sin = shape[deep].mean()
        del X
        A = np.stack([np.ones_like(t), t - t.mean(), shape], -1)
        P = np.linalg.pinv(A)
        Ainv = np.linalg.inv(A.T @ A)[2, 2]
        for corr in ('curve', 'curve+unspill'):
            if corr == 'curve+unspill':
                dY -= (cout[None] + (shape/sin)[:, None, None, None]*(cin - cout)[None]).astype(np.float32)
            for sch in ('own', 'grow', 'box'):
                Fb = {mg: pixel_rates(dY, nkeep[(sch, mg)]).sum(1)[:, bc].sum(-1)[:, hi] for mg in MARGINS}
                ref = Fb[MARGINS[-1]]/Fb[MARGINS[-1]].mean(0)
                for mg in MARGINS:
                    y = Fb[mg]/Fb[mg].mean(0) - ref
                    p = P @ y
                    e = y - A @ p
                    res[(v, corr, sch, mg)] = (-p[2], np.sqrt(Ainv*(e**2).sum(0)/(len(t) - 3)))
        del dY
    vis = sorted({k[0] for k in res})
    groups = {'TRAPPIST-1 (5 visits)': [v for v in vis if v.startswith('trappist1')], 'WASP-39': ['wasp39']}
    log('\n=== E. depth(limit = clamp - margin) - depth(margin 12 kDN), boxes > 30 kDN (ppm) ===')
    out = {}
    for corr in ('curve', 'curve+unspill'):
        for sch in ('own', 'grow', 'box'):
            for gname, vv in groups.items():
                row = []
                for mg in MARGINS:
                    d = np.concatenate([res[(v, corr, sch, mg)][0] for v in vv])
                    e = np.concatenate([res[(v, corr, sch, mg)][1] for v in vv])
                    ok = e > 0
                    if not ok.any():
                        row.append((0, 0))
                        continue
                    w = 1/e[ok]**2
                    row.append(((d[ok]*w).sum()/w.sum(), 1/np.sqrt(w.sum())))
                out[(corr, sch, gname)] = np.array(row)
                log(f'{corr:14s} {sch:4s} {gname:22s} ' + ' '.join(
                    f'-{mg/1e3:g}k:{m*1e6:+5.0f}+-{s_*1e6:2.0f}' for mg, (m, s_) in zip(MARGINS[:-1], row[:-1])))
    np.savez(OUT/'saturation_cut_E.npz', **{f'{c}|{s}|{g}': a for (c, s, g), a in out.items()}, margins=MARGINS)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, gname in zip(axs, groups):
        for corr, ls in (('curve', ':'), ('curve+unspill', '-')):
            for i, (sch, col) in enumerate((('own', '#1f4e9c'), ('grow', '#e07b39'), ('box', '#2ca25f'))):
                a = out[(corr, sch, gname)]
                ax.errorbar(MARGINS/1e3 + 0.08*i, a[:, 0]*1e6, a[:, 1]*1e6, ls=ls, marker='o', ms=4, color=col,
                            label=f'{corr}, flag {sch}')
        ax.axhspan(-20, 20, color='0.9', zorder=0)
        ax.axhspan(-10, 10, color='0.8', zorder=0)
        ax.axhline(0, color='k', lw=0.6)
        ax.invert_xaxis()
        ax.set_title(gname, fontsize=10)
        ax.set_xlabel('limit below each pixel\'s raw clamp (kDN)')
    axs[0].set_ylabel('depth - depth(limit 12 kDN below clamp) (ppm)')
    axs[0].set_ylim(-400, 400)
    axs[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(DOC/'saturation_cut_margin.png', dpi=120)


if __name__ == '__main__':
    if 'E' in sys.argv:
        part_e()
    if 'D' in sys.argv:
        part_d()
    args = sys.argv[1:] or ['A', 'B']
    if 'A' in args:
        part_a()
    if 'B' in args:
        report_b(part_b())
    if 'C' in args:
        report_c(part_c())
    (OUT/f'saturation_cut{"_" + "".join(a for a in args if a in "ABCDE")}{TAG}.txt').write_text('\n'.join(lines) + '\n')
