"""Near-fill transit test: light curves from the groups before a box fills.

For the 3-column boxes whose brightest pixel passes 38 kDN by read 5 (TRAPPIST-1's saturating columns), keep only
the group differences k whose end level (brightest pixel of the box and of the columns either side, median ramp)
is below a ceiling LMAX. Boxes are grouped by how many group differences they keep (n = 2, 3, 4); within a group
the same boxes give every depth, so a correct response gives equal D_k for k <= n. Ceilings 40, 45, 50, 55 kDN.
Responses as transit_test_bestmodel.py (ours: fitted without TRAPPIST-1 and WASP-39, on levels below 38 kDN, so
above that the curve is extrapolated).
  python prism_multi/transit_test_nearfill.py   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/transit_test_nearfill.txt, .npz; prism_multi/doc/box_conservation/transit_test_nearfill.png
"""
import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.ndimage import median_filter                                # noqa: E402

import flow_law as FL                                                  # noqa: E402
import transit_test_bestmodel as TB                                    # noqa: E402

OUT, DOC = TB.OUT, TB.DOC
CEIL = [40e3, 45e3, 50e3, 55e3]
NAMES = ['raw', [n for n in TB.NAMES if n.endswith('crds22') and n != 'crds22'][0], 'ours', 'ours+pix']
_BC = OUT/'box_curve_ceiling.npz'
if _BC.exists():                                                       # box-sum curves fitted up to 45 / 50 kDN
    _z = np.load(_BC)
    for _k, _c, _col in (('45000_4', 'box<45', '#6a3d9a'), ('50000_3', 'box<50', '#2ca25f')):
        TB.RESP[_c] = (lambda cc: (lambda X: X*(1 + TB.curve(cc, X))))(_z[_k])
        TB.COLORS[_c] = _col
        NAMES.append(_c)
_FO = OUT/'fill_onset_filled.npz'
if _FO.exists():                                                       # pixel-level fit to 50 kDN (fill_onset.py filled)
    _cc = np.load(_FO)['50000|+ onset rows + cols|train'][:6]
    TB.RESP['pix<50'] = lambda X: X*(1 + TB.curve(_cc, X))
    TB.COLORS['pix<50'] = '#e7298a'
    NAMES.append('pix<50')
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def box_series(v, vf):
    Xmed, _ = FL.levels(v, vf)
    bad = TB.bad_mask(Xmed)
    lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    colmax = Xmed.max(1)                                                # (5, 512)
    nbmax = np.maximum(np.maximum(colmax, np.roll(colmax, 1, -1)), np.roll(colmax, -1, -1))
    bmax = nbmax[:, bc].max(-1)                                         # (5, B): box + neighbours, per read
    L = {n: [] for n in NAMES}
    tt = []
    for i, f in enumerate(sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz'))):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        sl = slice(TB.SKIP, None) if i == 0 else slice(None)
        R = R[sl]
        X = TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None])
        del R
        for n in NAMES:
            L[n].append(np.diff(TB.RESP[n](X).sum(2)[..., bc].sum(-1), axis=1))     # (nb, 4, B)
        tt.append(z['mid_time'][sl])
        del X
    t = (np.concatenate(tt) - np.concatenate(tt)[0])*24
    return t, {n: np.concatenate(L[n]) for n in NAMES}, bmax


def depths(t, intr, Lb):
    """Lb (nb, n): depth per group difference with a shape from their mean."""
    s = median_filter(Lb.mean(1), 7, mode='nearest')
    base = np.polyval(np.polyfit(t[~intr], s[~intr], 1), t)
    shape = 1 - s/base
    shape = np.where(intr | (shape > 0.3*shape[intr].mean()), shape, 0)
    shape /= np.median(shape[intr])
    D, E = TB.fit_depths(t, Lb, shape)
    return D, E, np.average(D, weights=1/E**2)


def main():
    vf = FL.visit_files()
    res = {}
    for v in TB.VISITS:
        t, L, bmax = box_series(v, vf)
        pre = bmax[-1] < 38e3
        intr = TB.transit_flags(t, L['ours'][..., pre].sum((1, 2)))
        fill = bmax[-1] >= 38e3
        log(f'\n{v}: {fill.sum()} boxes pass 38 kDN by read 5; in transit {intr.sum()} blocks')
        for lm in CEIL:
            nk = np.cumprod(bmax[1:] < lm, axis=0).sum(0)               # group differences kept per box
            for n in (2, 3, 4):
                m = fill & (nk == n)
                if m.sum() == 0:
                    continue
                for name in NAMES:
                    D, E, Dm = depths(t, intr, L[name][:, :n][..., m].sum(-1))
                    res[(v, lm, n, name)] = (D - Dm, E, Dm, m.sum())
                    if name in ('raw', 'ours'):
                        log(f'  ceiling {lm/1e3:.0f} kDN, {m.sum():2d} boxes keep {n}: {name:10s} depth {Dm*1e6:6.0f};'
                            ' D_k - mean ' + ' '.join(f'{d*1e6:+5.0f}+-{e*1e6:3.0f}' for d, e in zip(D - Dm, E)))
    log('\n=== TRAPPIST-1, five visits pooled: D_k - mean (ppm) for the boxes that keep n group differences, chi2 '
        'about equal depths; WASP-39 the same ===')
    pooled = {}
    for lm in CEIL:
        for n in (2, 3, 4):
            for name in NAMES:
                vv = [v for v in TB.VISITS[:5] if (v, lm, n, name) in res]
                if not vv:
                    continue
                dd = np.array([res[(v, lm, n, name)][0] for v in vv])
                ee = np.array([res[(v, lm, n, name)][1] for v in vv])
                mu = (dd/ee**2).sum(0)/(1/ee**2).sum(0)
                se = 1/np.sqrt((1/ee**2).sum(0))
                chi = ((dd/ee)**2).sum()
                nb = sum(res[(v, lm, n, name)][3] for v in vv)
                pooled[(lm, n, name)] = (mu, se, chi, (n - 1)*len(vv), nb)
                w = res.get(('wasp39', lm, n, name))
                log(f'  ceiling {lm/1e3:.0f}, n={n} ({nb:2d} box-visits) {name:10s} '
                    + ' '.join(f'{x*1e6:+5.0f}+-{s*1e6:2.0f}' for x, s in zip(mu, se))
                    + f'  chi2 {chi:6.1f}/{(n - 1)*len(vv)}'
                    + (f'   WASP-39 ({w[3]}) ' + ' '.join(f'{x*1e6:+5.0f}+-{s*1e6:3.0f}' for x, s in zip(w[0], w[1]))
                       + f' chi2 {((w[0]/w[1])**2).sum():6.1f}/{n - 1}' if w else ''))
    (OUT/'transit_test_nearfill.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'transit_test_nearfill.npz', **{f'{lm:.0f}|{n}|{nm}': np.r_[p[0], p[1], p[2], p[3], p[4]]
                                                 for (lm, n, nm), p in pooled.items()})

    fig, axs = plt.subplots(1, len(CEIL), figsize=(18, 4.8), sharey=True)
    for ax, lm in zip(axs, CEIL):
        for i, name in enumerate(NAMES):
            xs, ys = [], []
            for n in (2, 3, 4):
                if (lm, n, name) in pooled:
                    mu, se, chi, dof, nb = pooled[(lm, n, name)]
                    x = (n - 2)*5 + np.arange(1, n + 1) + (i - (len(NAMES) - 1)/2)*0.12
                    ax.errorbar(x, mu*1e6, se*1e6, fmt='o', ms=5, color=TB.COLORS[name], lw=1.1, mec='white',
                                mew=0.5, label=name if n == 2 else None)
                    ax.text((n - 2)*5 + 1 + (n - 1)/2, 0.97, f'keep {n}: {nb} box-visits', ha='center', va='top',
                            fontsize=7.5, transform=ax.get_xaxis_transform())
                    if i == 2:
                        ax.text((n - 2)*5 + 1 + (n - 1)/2, 0.90, f'ours chi2 {chi:.0f}/{dof}', ha='center', va='top',
                                fontsize=7.5, color=TB.COLORS['ours'], transform=ax.get_xaxis_transform())
        ax.axhline(0, color='k', lw=0.6)
        for b in (4.5, 9.5):
            ax.axvline(b, color='0.8', lw=0.8)
        ax.set_xticks([1, 2, 6, 7, 8, 11, 12, 13, 14])
        ax.set_xticklabels(['1', '2', '1', '2', '3', '1', '2', '3', '4'])
        ax.set_title(f'keep group differences ending below {lm/1e3:.0f} kDN', fontsize=10)
        ax.set_xlabel('group difference k, by number kept')
        ax.grid(axis='y', color='0.92', lw=0.6)
    axs[0].set_ylabel('depth_k - mean depth (ppm), TRAPPIST-1 pooled')
    axs[0].set_ylim(-400, 400)
    axs[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('TRAPPIST-1 saturating columns (box peak > 38 kDN at read 5): do the group differences before the '
                 'ceiling agree on the depth?\n(ours fitted without TRAPPIST-1/WASP-39 on levels < 38 kDN; above '
                 'that the curve is extrapolated)', fontsize=10, y=1.03)
    fig.savefig(DOC/'transit_test_nearfill.png', dpi=110, bbox_inches='tight')


if __name__ == '__main__':
    main()
