"""Per-group transit test of the best star-trained model (crds_compare.py): do the four group differences of a
transit see the same depth once linearised?

Same test as box_transit_test.py: per block (20 integrations), the linearised group differences k = 1..4 summed over
3-column boxes (rows 4-27, so row-to-row charge flow cancels inside a box), in classes of the box's peak level at
read 5. Each group difference's light curve is fitted with a + b t + D_k s(t) (s = transit shape from their mean); a
correct response gives equal D_k. Responses Q(X) applied per pixel:
  raw        none
  box        the old 3-column box curve (box_transit_test.npz)
  crds22     CRDS 0022 per pixel
  1.69crds22 CRDS 0022 x the amplitude fitted with our flow (crds_compare.py, without TRAPPIST-1/WASP-39)
  ours       our common curve (fit without TRAPPIST-1 and WASP-39)
  ours+pix   our curve + each pixel's d_p u term (same fit; d_p of TRAPPIST-1/WASP-39 pixels come from other targets)
Classes: peak 0-10 kDN, 10-38 kDN (the model's range), and boxes whose peak pixel passes 38 kDN by read 5
(TRAPPIST-1's saturated columns; outside the fitted range: curve extrapolated, no fill physics).
  python prism_multi/transit_test_bestmodel.py   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/transit_test_bestmodel.txt, .npz; prism_multi/doc/box_conservation/transit_test_bestmodel.png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.ndimage import median_filter                                # noqa: E402

import crds_compare as CC                                              # noqa: E402
import flow_law as FL                                                  # noqa: E402
import joint_shared_law as SL                                          # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
SC, LFILL, W, SKIP = 6e4, 38e3, 3, 3
VISITS = ['trappist1_1331o001', 'trappist1_1331o002', 'trappist1_1331o003', 'trappist1_1331o104',
          'trappist1_9256o013', 'wasp39']
CLS = [(0, 10e3), (10e3, LFILL), (LFILL, 1e6)]
CLSN = ['peak 0-10 kDN', 'peak 10-38 kDN', 'peak > 38 kDN (fills)']
lines = []

Z = np.load(OUT/'crds_compare.npz')
C_OURS = Z['held-out_ours'][SL.C_CUR]
C_PIX = Z['held-out_pix'][SL.C_CUR]
DP = Z['dp_held-out'].reshape(24, 512)
GC = Z['gcoef']
A22 = float(Z['held-out_crds22af'][CC.C22])
C_BOX = np.load(OUT/'box_transit_test.npz')['c']


def curve(c, X):
    return sum(cn*(X/SC)**(n + 1) for n, cn in enumerate(c))


RESP = {'raw': lambda X: X,
        'box': lambda X: X*(1 + curve(C_BOX, X)),
        'crds22': lambda X: X + CC.Q22(X),
        f'{A22:.2f}crds22': lambda X: X + A22*CC.Q22(X),
        'ours': lambda X: X*(1 + curve(C_OURS, X)),
        'ours+pix': lambda X: X*(1 + curve(C_PIX, X) + DP*curve(GC, X))}
NAMES = list(RESP)
COLORS = dict(zip(NAMES, ['#8c8c8c', '#c7a76c', '#7fa6dd', '#1f4e9c', '#e07b39', '#b8202f']))


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def bad_mask(X, exempt_hot=True):
    """pixels whose first group difference is far from their row neighbours'. exempt_hot=True keeps the old
    exemption of the HOT columns (they were skipped by box_cols); the pipeline (flag_pipeline.py) passes False, so
    the hot pixels in them (rows 9/21/23 of columns 257/130/256) are replaced like any other bad pixel"""
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    if exempt_hot:
        bad[:, FL.HOT] = False
    return bad


def fix(X, bad):
    Xn = np.median(np.stack([np.roll(X, s, axis=-1) for s in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad, Xn, X)


def box_cols(lo, hi, skip_hot=True):
    """3-column boxes. skip_hot=True leaves out the HOT columns 124-131 and 256-258 (old convention); skip_hot=False
    keeps those same boxes and tiles the gaps they leave with further boxes from each gap's first column, so every
    old bin stays as it was"""
    out = []
    for a, b in [(lo, 123), (132, 255), (259, hi)]:
        for c0 in range(a, b + 1 - W + 1, W):
            out.append(np.arange(c0, c0 + W))
    if not skip_hot:
        used = np.zeros(512, bool)
        used[np.concatenate(out)] = True
        free = np.where(~used[:hi + 1] & (np.arange(hi + 1) >= lo))[0]
        for run in np.split(free, np.where(np.diff(free) > 1)[0] + 1):
            for c0 in range(run[0], run[-1] + 1 - W + 1, W) if len(run) else []:
                out.append(np.arange(c0, c0 + W))
        out.sort(key=lambda x: x[0])
    return np.array(out)


def transit_flags(t, wl):
    s = median_filter(wl, 9, mode='nearest')
    n = len(t)
    e = np.r_[0:int(0.15*n), int(0.85*n):n]
    s = s/np.polyval(np.polyfit(t[e], s[e], 1), t)
    depth = 1 - np.percentile(s, 2)
    idx = np.where(s < 1 - 0.5*depth)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
    best = max(runs, key=len)
    flag = np.zeros(n, bool)
    flag[best[0]:best[-1] + 1] = True
    return flag


def fit_depths(t, L, shape):
    A = np.stack([np.ones_like(t), t - t.mean(), shape], -1)
    D, E = [], []
    for k in range(L.shape[1]):
        y = L[:, k]
        p, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ p
        cov = np.linalg.inv(A.T @ A)*np.var(r)*len(y)/(len(y) - 3)
        D.append(-p[2]/p[0])
        E.append(np.sqrt(cov[2, 2])/p[0])
    return np.array(D), np.array(E)


def main():
    vf = FL.visit_files()
    summary = {}
    for v in VISITS:
        Xmed, _ = FL.levels(v, vf)
        bad = bad_mask(Xmed)
        colsum = (Xmed[1] - Xmed[0]).sum(0)
        lit = np.where(colsum > 300)[0]
        bc = box_cols(max(lit.min(), 16), min(lit.max(), 500))
        pk = Xmed.max(1)[..., bc].max(-1)[-1]
        sel = [(pk >= a) & (pk < b) for a, b in CLS]
        Ls = {n: [] for n in NAMES}
        tt = []
        files = sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))
        for i, f in enumerate(files):
            z = np.load(f)
            R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
            sl = slice(SKIP, None) if i == 0 else slice(None)
            R = R[sl]
            X = fix(FL.level_of(R, 1), bad[None, None])
            del R
            for n in NAMES:
                Qc = RESP[n](X).sum(2)                                        # (nb, 5, 512) column sums
                dQ = np.diff(Qc[..., bc].sum(-1), axis=1)                     # (nb, 4, B)
                Ls[n].append(np.stack([dQ[..., s].sum(-1) for s in sel], 1))  # (nb, ncls, 4)
            tt.append(z['mid_time'][sl])
            del X
        t = (np.concatenate(tt) - np.concatenate(tt)[0])*24
        L = {n: np.concatenate(Ls[n]) for n in NAMES}
        intr = transit_flags(t, L['ours'][:, :2].sum((1, 2)))                 # time only, from the pre-fill boxes
        log(f'\n{v}: {len(t)} blocks, in transit {intr.sum()} ({t[intr].min():.2f}-{t[intr].max():.2f} h); boxes '
            + ', '.join(f'{s.sum()} {c}' for s, c in zip(sel, CLSN)))
        for j in range(len(CLS)):
            if sel[j].sum() == 0:
                continue
            for n in NAMES:
                Lj = L[n][:, j]
                s = median_filter(Lj.mean(1), 7, mode='nearest')
                base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
                shape = 1 - s/base
                shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
                shape /= np.median(shape[intr])
                D, E = fit_depths(t, Lj, shape)
                Dm = np.average(D, weights=1/E**2)
                summary[(v, j, n)] = (D, E, Dm)
                log(f'  {CLSN[j]:22s} {n:11s} depth {Dm*1e6:6.0f} ppm; D_k - mean (ppm) '
                    + ' '.join(f'{(d - Dm)*1e6:+6.0f}+-{e*1e6:3.0f}' for d, e in zip(D, E))
                    + f'   chi2 {(((D - Dm)/E)**2).sum():5.1f}/3')

    log('\n=== D_k - mean depth (ppm of flux), weighted over the five TRAPPIST-1 visits; chi2 of all four group '
        'differences of all five visits about equal depth (dof = 15 = 5 x 3) ===')
    pooled = {}
    for j in range(len(CLS)):
        for n in NAMES:
            vv = [v for v in VISITS[:5] if (v, j, n) in summary]
            if not vv:
                continue
            dd = np.array([summary[(v, j, n)][0] - summary[(v, j, n)][2] for v in vv])
            ee = np.array([summary[(v, j, n)][1] for v in vv])
            mu = (dd/ee**2).sum(0)/(1/ee**2).sum(0)
            se = 1/np.sqrt((1/ee**2).sum(0))
            chi = ((dd/ee)**2).sum()
            pooled[(j, n)] = (mu, se, chi, 3*len(vv))
            w = summary.get(('wasp39', j, n))
            log(f'  {CLSN[j]:22s} {n:11s} TRAPPIST-1 ' + ' '.join(f'{m*1e6:+5.0f}+-{s*1e6:2.0f}' for m, s in zip(mu, se))
                + f'  chi2 {chi:6.1f}/{3*len(vv)}'
                + ('   WASP-39 ' + ' '.join(f'{(d - w[2])*1e6:+5.0f}+-{e*1e6:3.0f}' for d, e in zip(w[0], w[1]))
                   + f' chi2 {(((w[0] - w[2])/w[1])**2).sum():5.1f}/3' if w else ''))
    np.savez(OUT/'transit_test_bestmodel.npz', names=np.array(NAMES),
             **{f'{v}|{j}|{n}': np.r_[D, E, Dm] for (v, j, n), (D, E, Dm) in summary.items()})
    (OUT/'transit_test_bestmodel.txt').write_text('\n'.join(lines) + '\n')

    fig, axs = plt.subplots(2, 3, figsize=(17, 8), sharex=True)
    for j in range(len(CLS)):
        for row, which in enumerate(('TRAPPIST-1 (5 visits pooled)', 'WASP-39')):
            ax = axs[row, j]
            for i, n in enumerate(NAMES):
                off = (i - 2.5)*0.1
                if row == 0:
                    if (j, n) not in pooled:
                        continue
                    mu, se, chi, dof = pooled[(j, n)]
                else:
                    if ('wasp39', j, n) not in summary:
                        continue
                    D, se, Dm = summary[('wasp39', j, n)]
                    mu = D - Dm
                    chi, dof = ((mu/se)**2).sum(), 3
                ax.errorbar(np.arange(1, 5) + off, mu*1e6, se*1e6, fmt='o', ms=6, color=COLORS[n], lw=1.2,
                            label=f'{n}  (chi2 {chi:.0f}/{dof})', mec='white', mew=0.6)
            ax.axhline(0, color='k', lw=0.6)
            ax.set_title(f'{which}: {CLSN[j]}', fontsize=10)
            ax.grid(color='0.92', lw=0.6)
            ax.legend(fontsize=7.5, loc='best')
            if row == 1:
                ax.set_xlabel('group difference k (2-1, 3-2, 4-3, 5-4)')
            if j == 0:
                ax.set_ylabel('depth_k - mean depth (ppm)')
            ax.set_xticks([1, 2, 3, 4])
    for ax in axs.ravel():
        lo, hi = ax.get_ylim()
        lim = min(max(abs(lo), abs(hi)), 2500)
        ax.set_ylim(-lim, lim)
    fig.suptitle('Transit depth per group difference, linearised by each response (3-column boxes; equal depths = '
                 'correct response)\nour models fitted without TRAPPIST-1 and WASP-39; the > 38 kDN class is outside '
                 'the fitted range (no fill physics)', fontsize=10)
    fig.tight_layout()
    fig.savefig(DOC/'transit_test_bestmodel.png', dpi=110)


if __name__ == '__main__':
    main()
