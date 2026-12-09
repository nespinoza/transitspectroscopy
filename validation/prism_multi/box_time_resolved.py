"""Is the star's ramp shape constant in time? The common box-sum curve applied block by block.

The curve fitted on median ramps (box_conservation.py, 3-column boxes, no time term) is a function of level
only. Applied to every block of 20 integrations (~27 s), the linearised gains of each 3-column box should be flat
through the ramp at all times. Anything that depends on history (persistence carried from the previous ramp,
the first minutes of an exposure) or on the visit's time (drifts) leaves a residual pattern in time. The
transit lowers the level at fixed timing: a level-only curve predicts no change of the residual pattern in
transit, but a carried-over term would change.
Per block and box: r_k = dQ_k / mean(dQ) - 1 (gains 2-5, while every pixel is below LFILL), averaged over boxes
weighted by their rate, in two classes of peak level at read 5 (< 10 kDN, 10-38 kDN).
In transit: blocks with white light below the out-of-transit level by more than half the depth (from the data).
  python prism_multi/box_time_resolved.py   (from validation/)
Output: runs/prism_multi/diff/box_time_resolved.txt; prism_multi/doc/box_conservation/time_resolved.png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.ndimage import median_filter, uniform_filter1d             # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
z = np.load(OUT/'box_conservation.npz')
C, NC, SC = z['3_nog'], int(z['nc']), float(z['sc'])
LFILL, W = 38e3, 3
RW = np.arange(4, 28)
HOT = [124, 125, 126, 129, 130, 131, 256, 257, 258]
VISITS = ['trappist1_1331o001', 'trappist1_1331o002', 'trappist1_1331o003', 'trappist1_1331o104',
          'trappist1_9256o013', 'wasp39']
CLS = [(0, 10e3), (10e3, 38e3)]
import os
FIX = os.environ.get('BTR_FIX', '1') == '1'
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def box_cols(lo, hi):
    out = []
    for a, b in [(lo, 123), (132, 255), (259, hi)]:
        for c0 in range(a, b + 1 - W + 1, W):
            out.append(np.arange(c0, c0 + W))
    return np.array(out)


res = {}
for v in VISITS:
    files = sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))
    rk, tt, wl, nbx = [], [], [], []
    bc = None
    bad = None
    for f in files:
        zz = np.load(f)
        R = (zz['blk'] - zz['bgblk'][:, :, None])[:, :, RW]               # (nb, 5, nr, 512)
        X = R - R[:, :1] + (R[:, 1:2] - R[:, :1])
        del R
        if bc is None:
            colsum = np.median((X[:, 1] - X[:, 0]).sum(1), axis=0)
            lit = np.where(colsum > 300)[0]
            bc = box_cols(max(lit.min(), 16), min(lit.max(), 500))
            # bad pixels from the median ramp, as box_conservation.fix_bad (first gain far from row neighbours)
            g = np.median(X[:, 0], axis=0)
            nb_ = np.stack([np.roll(g, s_, axis=1) for s_ in (-2, -1, 1, 2)])
            m_ = np.median(nb_, axis=0)
            s_ = 1.4826*np.median(np.abs(nb_ - m_), axis=0)
            bad = np.abs(g - m_) > 8*np.maximum(s_, 0.15*np.abs(m_)) + 30
            bad[:, HOT] = False
        if FIX:
            Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
            X = np.where(bad[None, None], Xn, X)
            del Xn
        Q = X*(1 + sum(c*(X/SC)**(n + 1) for n, c in enumerate(C)))       # linearised levels
        Qc = Q.sum(2)                                                       # (nb, 5, 512) column sums
        Xmax = X.max(2)
        dQ = np.diff(Qc[..., bc].sum(-1), axis=1)                           # (nb, 4, B)
        mx = Xmax[..., bc].max(-1)                                          # (nb, 5, B)
        ok = np.cumprod(mx[:, 1:] < LFILL, axis=1).astype(bool)
        good = (ok.sum(1) >= 2) & (dQ[:, 0] > 20)
        ok &= good[:, None]
        nk = np.maximum(ok.sum(1), 1)
        F = (dQ*ok).sum(1)/nk                                               # (nb, B)
        r = np.where(ok, dQ/F[:, None] - 1, np.nan)
        pk = mx[:, -1]
        out = np.full((len(dQ), len(CLS), 4), np.nan)
        for j, (a, b) in enumerate(CLS):
            sel = (pk >= a) & (pk < b) & good
            wgt = np.where(sel[:, None] & ok, F[:, None], 0)
            out[:, j] = (np.nan_to_num(r)*wgt).sum(-1)/np.maximum(wgt.sum(-1), 1e-9)
            out[:, j][wgt.sum(-1) == 0] = np.nan
        rk.append(out)
        tt.append(zz['mid_time'])
        wl.append(F.sum(1))                                                 # white light of the boxes
        nbx.append([(((pk >= a) & (pk < b) & good).sum(1)).mean() for a, b in CLS])
        del X, Q
    rk, tt, wl = np.concatenate(rk), np.concatenate(tt), np.concatenate(wl)
    th = (tt - tt[0])*24
    # in transit from the white light
    s = median_filter(wl, 9, mode='nearest')
    oot = np.median(s[(s > np.percentile(s, 40))])
    depth = oot - np.percentile(s, 2)
    intr = s < oot - 0.5*depth
    res[v] = (th, rk, wl/oot, intr)
    log(f'\n{v}: {len(th)} blocks, {intr.sum()} in transit (depth {depth/oot*1e2:.2f}%), boxes per class '
        f'{np.round(np.mean(nbx, 0)).astype(int)}')
    for j, (a, b) in enumerate(CLS):
        R_ = rk[:, j]
        oo = ~intr & (np.arange(len(th)) >= 10)
        sd = np.nanstd(R_[oo], axis=0)
        m_oot = np.nanmean(R_[oo], axis=0)
        first = np.nanmean(R_[:3], axis=0)
        early = np.nanmean(R_[3:10], axis=0)
        it = np.nanmean(R_[intr], axis=0)
        e_it = sd/np.sqrt(max(intr.sum(), 1))
        log(f'  peak {a/1e3:.0f}-{b/1e3:.0f} kDN, r_k (1e-4) for gains 2-5:   scatter per block '
            + ' '.join(f'{x*1e4:5.1f}' for x in sd))
        log('     out of transit (blocks >= 10)  ' + ' '.join(f'{x*1e4:+6.1f}' for x in m_oot))
        log('     blocks 0-2 minus oot           ' + ' '.join(f'{(x - y)*1e4:+6.1f}' for x, y in zip(first, m_oot))
            + f'   (+-{sd.mean()/np.sqrt(3)*1e4:.1f})')
        log('     blocks 3-9 minus oot           ' + ' '.join(f'{(x - y)*1e4:+6.1f}' for x, y in zip(early, m_oot))
            + f'   (+-{sd.mean()/np.sqrt(7)*1e4:.1f})')
        log('     in transit minus oot           ' + ' '.join(f'{(x - y)*1e4:+6.1f}' for x, y in zip(it, m_oot))
            + '   (+-' + '/'.join(f'{x*1e4:.1f}' for x in e_it) + ')')
        # slow trend over the visit (out of transit): slope per hour of r_5 - r_2
        d52 = R_[:, 3] - R_[:, 0]
        m = oo & np.isfinite(d52)
        if m.sum() > 10:
            p = np.polyfit(th[m], d52[m], 1)
            log(f'     trend of r_5 - r_2 out of transit: {p[0]*1e4:+.2f} 1e-4 per hour over {th[m].max():.1f} h')
(OUT/'box_time_resolved.txt').write_text('\n'.join(lines) + '\n')

fig, ax = plt.subplots(len(VISITS), 2, figsize=(12, 2.0*len(VISITS)), sharex='row')
cols = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']
for i, v in enumerate(VISITS):
    th, rk, wl, intr = res[v]
    for j in range(2):
        a = ax[i, j]
        for k in range(4):
            y = rk[:, j, k]
            ok = np.isfinite(y)
            if ok.sum() < 10:
                continue
            a.plot(th[ok], uniform_filter1d(y[ok], 5)*1e4, color=cols[k], lw=0.9, label=f'gain {k + 2}')
        a.axvspan(th[intr].min(), th[intr].max(), color='0.5', alpha=0.12)
        a.axhline(0, color='0.7', lw=0.5)
        a.set_ylim(-15, 15)
        a.set_title(f'{v}: boxes peaking {CLS[j][0]/1e3:.0f}-{CLS[j][1]/1e3:.0f} kDN', loc='left', fontsize=8)
        if j == 0:
            a.set_ylabel('r_k (1e-4)')
ax[0, 0].legend(frameon=False, ncol=4, fontsize=7)
for a in ax[-1]:
    a.set_xlabel('time since exposure start (h)')
fig.tight_layout()
fig.savefig(DOC/'time_resolved.png', dpi=140)
