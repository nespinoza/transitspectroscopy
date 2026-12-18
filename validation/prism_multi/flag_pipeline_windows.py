"""How tall must the mask around a flagged pixel be? Window series on the saved corrected group differences of
flag_pipeline.py (extract <visit> lo:hi).

Masks, all set once from the median ramp and applied from the group difference in which the pixel is flagged:
  grow +-n rows x +-1 column, n = 2 (the new step) ... 8
  grow +-3 rows x +-2 columns
  overflow: +-2 rows per group difference the pixel spends flagged (+-2 if flagged only in the last, +-6 if
    flagged from the second of four), a per-pixel window that grows with how long the pixel overflows
  column: every row of a column stops at the column's first flagged pixel
  box: every pixel of a 3-column box stops at the box's first flagged pixel (the current step)
For each, the depth of every touched box minus its depth with box flags, from the ratio of the two light curves
regressed on the white-light transit shape (flag_pipeline_fit.diff). If spill beyond the window biases the new step,
the difference shrinks as the window grows.
  python prism_multi/flag_pipeline_windows.py <visit>
Output: runs/prism_multi/pipeline/<visit>/windows.txt, windows.npz, windows.png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import flag_pipeline_fit as P  # noqa: E402
import spill_model as SM  # noqa: E402


def grow(fl, nr, nc=1):
    g = fl.copy()
    for dr in range(-nr, nr + 1):
        for dc in range(-nc, nc + 1):
            g |= SM.sh(fl, dr, dc)
    return g


def rates(dY, flag):
    keep = ~flag
    keep[0] |= ~keep.any(0)
    return (dY*keep[None]).sum(1)/keep.sum(0)[None]


def main(v):
    z = np.load(P.OUT/v/'extract_dy.npz')
    dY, cols, fl, bc = z['dY'], z['cols'], z['fl'], z['bc']
    K = fl.shape[0]
    D = P.load(v)
    A, sel = P.ratio_design(v, D)
    flc = fl[..., cols]
    masks = {}
    for n in range(2, 9):
        masks[f'grow +-{n} rows'] = grow(flc, n)
    masks['grow +-3 rows x +-2 cols'] = grow(flc, 3, 2)
    first = np.where(flc.any(0), np.argmax(flc, 0), K)                       # first flagged group difference
    ad = np.zeros_like(flc)
    for k0 in range(K):
        src = flc & (first == k0)[None]
        if src.any():
            ad |= grow(src, 2*(K - k0))
    masks['overflow 2 rows/flagged gd'] = ad
    nfirst = [int((first == k0).sum()) for k0 in range(K)]
    nk = (~flc).sum(0)
    ncol = nk.min(0)
    masks['column'] = np.arange(K)[:, None, None] >= ncol[None, None, :]
    inbox = [j for j, b in enumerate(bc) if b[0] >= cols[0] and b[-1] <= cols[-1]]
    bl = np.array([np.searchsorted(cols, bc[j]) for j in inbox])                 # local column indices per box
    nbox = nk[:, bl].min((0, 2))
    mb = flc.copy()
    for j, b in enumerate(bl):
        mb[:, :, b] = np.arange(K)[:, None, None] >= nbox[j]
    masks['box (current step)'] = mb
    kp = ~D['drop'][cols][bl]                                                     # screened columns
    F = {name: (rates(dY, m).sum(1)[:, bl]*kp[None]).sum(-1)[sel] for name, m in masks.items()}   # (nb, nbox)
    ref = F['box (current step)']
    touched = [i for i in range(len(bl)) if any(np.any(F[n][:, i] != ref[:, i]) for n in F)]
    wl = D['wlb'][np.array(inbox)]
    res = {}
    lines = [f'{v}: depth(mask) - depth(box flags), ppm, per box touched by any mask (ratio light curves)',
             '  ' + ' '*26 + ' '.join(f'{wl[i]:6.3f}' for i in touched) + '   mean (weighted)']
    lines.insert(1, '  flagged pixels by first flagged group difference: ' +
                 ', '.join(f'gd{k0 + 1} {n}' for k0, n in enumerate(nfirst)))
    for name, Fm in F.items():
        if name.startswith('box'):
            continue
        d, e = [], []
        for i in touched:
            dd, ee, bt, _ = P.ratio_depth(Fm[:, i]/ref[:, i], A)
            d.append(dd)
            e.append(ee*bt)
        d, e = np.array(d), np.array(e)
        u = e > 0.5                                                    # bins where this mask differs from box flags
        w = 1/e[u]**2
        res[name] = (d, e)
        light = np.diff(z['Xmed'][..., cols], axis=0)[:, :, bl[touched]]
        kept = ((~masks[name][:, :, bl[touched]])*light).sum()/light.sum()
        lines.append(f'  {name:26s}' + ' '.join(f'{x:+6.0f}' for x in d) +
                     f'   {(d[u]*w).sum()/w.sum():+5.0f} +- {1/np.sqrt(w.sum()):.0f}   light kept {kept*100:.1f}%')
    light = np.diff(z['Xmed'][..., cols], axis=0)[:, :, bl[touched]]
    lines.append(f'  {"box (current step)":26s} light kept '
                 f'{((~masks["box (current step)"][:, :, bl[touched]])*light).sum()/light.sum()*100:.1f}%')
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/'windows.txt').write_text(txt + '\n')
    np.savez(P.OUT/v/'windows.npz', wl=wl[touched], **{k: np.array(x) for k, x in res.items()})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=(2.2, 1)))
    cm = plt.get_cmap('viridis')
    names = [k for k in res if k.startswith('grow +-') and 'cols' not in k]
    for i, k in enumerate(names):
        axs[0].plot(wl[touched], res[k][0], 'o-', ms=3, lw=1, color=cm(i/(len(names) - 1)), label=k)
    axs[0].axhline(0, color='0.3', lw=0.8)
    axs[0].set_xlabel('wavelength (um)')
    axs[0].set_ylabel('depth(mask) - depth(box flags) (ppm)')
    axs[0].legend(fontsize=7, ncol=2)
    axs[0].set_title(f'{P.target(v)["name"]}: how the depth of the touched bins moves with the mask', fontsize=9)
    nn = [int(k.split('+-')[1].split()[0]) for k in names]
    def wmean(k):
        d, e = res[k]
        u = e > 0.5
        return np.average(d[u], weights=1/e[u]**2)
    mu = [wmean(k) for k in names]
    axs[1].plot(nn, mu, 'o-', color='k')
    axs[1].axhline(0, color='0.3', lw=0.8)
    axs[1].set_xlabel('mask half-height (rows)')
    axs[1].set_ylabel('weighted mean over touched bins (ppm)')
    fig.tight_layout()
    fig.savefig(P.OUT/v/'windows.png', dpi=130)


if __name__ == '__main__':
    main(sys.argv[1])
