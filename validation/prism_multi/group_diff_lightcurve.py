"""Light curve of the difference between single-group dimming estimates (physical model, same estimator as
pixel_transit_cut.py): e_g(t) - e_2(t), mean over the patch columns whose group g ends at 30-53 kDN (column and
neighbours). A real response error has the transit's shape; a drift or step that only projects onto it does not.
  python prism_multi/group_diff_lightcurve.py <tag> <t1new tag> <run args>   (from validation/)
Output: prism_multi/doc/pixel/group_diff_lc_<tag>.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src = open('prism_multi/pixel_transit_cut.py').read().split('lines, store = [], {}')[0]
exec(compile(src, 'prism_multi/pixel_transit_cut.py', 'exec'))
DOC = Path('prism_multi/doc/pixel')
fig, ax = plt.subplots(len(VIS), 1, figsize=(11, 2.3*len(VIS)), sharex=False)
for a, (k, (stem, bname, D0)) in zip(ax, VIS.items()):
    R, T = [], []
    for f in sorted(glob.glob(stem + '_*.npz')):
        zz = np.load(f)
        R.append(zz['ramps'].astype(np.float32))
        T.append(zz['mid_time'])
    R, T, ca = np.concatenate(R), np.concatenate(T), zz['cols']
    ng = R.shape[1]
    p = shape(T, gains(R[:, :1], 1)[:, 0][:, RSEL].sum(1), ca)
    oot = p == 0
    jw = np.isin(ca, np.arange(cols[0] - 1, cols[-1] + 2))
    Xw = R[..., jw].astype(float)
    G = gains(Xw[..., 1:-1], 1)[:, :, RSEL].sum(2)
    pw = np.median(Xw[oot], 0).max(1)
    peak3 = np.maximum(np.maximum(pw[:, :-2], pw[:, 1:-1]), pw[:, 2:])
    Rg = model_R(k, ng, D0)
    e = G/Rg[None]            # (blocks, groups, cols): changes by exactly -D in transit if the model is right
    th = (T - T.mean())*24
    nb = max(len(T)//60, 1)
    for g, c in ((2, 'C0'), (3, 'C3')):
        sel = (peak3[g] >= 3e4) & (peak3[g] < 5.3e4)
        if sel.sum() < 2:
            continue
        y = (e[:, g, sel] - e[:, 1, sel]).mean(1)
        A = np.stack([np.ones_like(th), th, th**2, -p], 1)
        cf, *_ = np.linalg.lstsq(A, y, rcond=None)
        yb = y - A[:, :3] @ cf[:3]
        n = len(T)//nb*nb
        a.plot(th[:n].reshape(-1, nb).mean(1), yb[:n].reshape(-1, nb).mean(1)*1e6, 'o-', c=c, ms=2.5, lw=0.8,
               label=f'group {g+1} - group 2 ({sel.sum()} cols): depth difference {cf[3]*1e6:+.0f} ppm')
        a.plot(th, -cf[3]*p*1e6, c=c, lw=0.8, alpha=0.6)
    a.plot(th, -p*200, c='0.6', lw=0.6, ls=':', label='transit shape (x200 ppm)')
    a.axhline(0, c='0.8', lw=0.5)
    a.set_title(k, fontsize=9)
    a.legend(fontsize=7, loc='lower left')
    a.set_ylabel('ppm')
ax[-1].set_xlabel('hours from mid-visit')
fig.suptitle('Single-group dimming estimates, group g minus group 2, columns at 30-53 kDN (quadratic baseline removed)',
             fontsize=10)
fig.tight_layout()
fig.savefig(DOC/f'group_diff_lc_{TAG}.png', dpi=110)
