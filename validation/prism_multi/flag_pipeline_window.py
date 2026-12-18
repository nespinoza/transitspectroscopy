"""Diagnostic for flag_pipeline.py: does a taller window than grow 5x3 change the depths? Depth differences between
any two extracted flux sets (e.g. 'grow 7x3' - 'grow'), per touched box, from the ratio of their light curves
regressed on the white-light transit shape (flag_pipeline_fit.diff, generalised).
  python prism_multi/flag_pipeline_window.py <visit> ['grow 7x3'] [grow]
Output: runs/prism_multi/pipeline/<visit>/window_<a>_vs_<b>.txt
"""
import sys

import numpy as np

import flag_pipeline_fit as P


def main(v, a='grow 7x3', b='grow'):
    z = np.load(P.OUT/v/'extract.npz')
    D = P.load(v)
    bc = z['bc']
    keep = ~D['drop'][bc]
    Fa = (z[f'flux|{a}'][:, bc]*keep[None]).sum(-1).astype(float)
    Fb = (z[f'flux|{b}'][:, bc]*keep[None]).sum(-1).astype(float)
    A, sel = P.ratio_design(v, D)
    touched = np.where(np.any(Fa != Fb, axis=0) & D['good'])[0]
    lines = [f'{v}: depth({a}) - depth({b}) per box they differ in (ratio light curve; error x beta)']
    out = []
    for j in touched:
        d, e, bt, sd = P.ratio_depth(Fa[sel, j]/Fb[sel, j], A)
        out.append((j, D['wlb'][j], d, e*bt))
        lines.append(f'  box {j:3d}  {D["wlb"][j]:.3f} um  {d:+7.0f} +- {e*bt:4.0f} ppm')
    o = np.array(out)
    w = 1/o[:, 3]**2
    mu = (o[:, 2]*w).sum()/w.sum()
    lines.append(f'  weighted mean {mu:+.0f} +- {1/np.sqrt(w.sum()):.0f} ppm, chi2 about zero '
                 f'{((o[:, 2]/o[:, 3])**2).sum():.1f}/{len(o)}, about the mean {(((o[:, 2] - mu)/o[:, 3])**2).sum():.1f}/{len(o) - 1}')
    txt = '\n'.join(lines)
    print(txt)
    (P.OUT/v/f'window_{a.replace(" ", "")}_vs_{b.replace(" ", "")}.txt').write_text(txt + '\n')
    np.save(P.OUT/v/f'window_{a.replace(" ", "")}_vs_{b.replace(" ", "")}.npy', o)


if __name__ == '__main__':
    main(*sys.argv[1:])
