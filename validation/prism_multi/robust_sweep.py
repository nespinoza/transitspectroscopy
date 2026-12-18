"""Clip level sweep for the robust fit: fixed K = 10, 9, ..., 5 (each iterated to convergence from scratch) and a
stepped schedule (converge at 10, then continue from that drop list at 9, 8, ..., 5).
Model M2 (current + row + column drift), 50 kDN ceiling, bad pixels from PRISM_BAD (default the pixel screen),
train = all non-held visits without WASP-103. Lower K always lowers a score computed after removing that fit's own
outliers, so every fit is scored on one common held-out pixel set: the pixels kept by the K = 10 fit's thresholds.
Also reported: training pixels dropped, overall and by the level reached at the last group.
  PRISM_ARCHIVE=1 python prism_multi/robust_sweep.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/robust_sweep_<bad>.txt
"""
import re
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import robust_fit as R

KS = (10, 9, 8, 7, 6, 5)
LB = np.array([0, 20e3, 30e3, 38e3, 45e3, 1e9])


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    R.KEEP_IN_MEMORY = True
    tag = FL.BAD
    vf = FL.visit_files()
    R.build(vf, tag)
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    train = [v for v in vf if v not in held and v not in W103]
    SCS = {'H1': [v for v in held if not new(v)], 'H2': [v for v in held if new(v)], 'WASP-103': W103,
           'TOI-4010': [v for v in vf if v.startswith('toi4010')], 'WASP-19 b': ['wasp19b']}
    T = SL.T_of(DT.NP, SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL)
    fits = {}
    for k in KS:
        print(f'fixed K = {k}', flush=True)
        o = {}
        fits[f'fixed {k}'] = R.fit(tag, train, T, True, k=k, maxit=15, out=o) + (o['drop'],)
    o = {}
    th, thr, frac, nit = R.fit(tag, train, T, True, k=10, maxit=15, out=o)
    tot_it = nit
    for k in KS[1:]:
        print(f'stepped K = {k}', flush=True)
        o2 = {}
        th, thr, frac, nit = R.fit(tag, train, T, True, k=k, drop0=o['drop'], maxit=15, out=o2)
        tot_it += nit
        o = o2
        fits[f'stepped 10->{k}'] = (th, thr, frac, tot_it, o['drop'])
    # common held-out pixel set: kept by the fixed K = 10 fit
    th10, thr10 = fits['fixed 10'][0], fits['fixed 10'][1]
    keep = {}
    for vs in SCS.values():
        for v in vs:
            y, A, pid, FLv = R.load(tag, v)
            u, inv, r, Fu = R.pixel_scores(y, A, pid, FLv, th10)
            keep[v] = ~thr10.bad(r, Fu)[inv]
    # level of every training pixel (for the drop breakdown)
    lines = [f'bad pixels: {tag}; {len(train)} training visits; scores on the held-out pixels kept by the K = 10 fit; '
             f'"all" = every held-out pixel',
             f'{"fit":16s} {"it":>3s} {"dropped":>8s}  ' + ' '.join(f'{a/1e3:.0f}-{b/1e3:.0f}k'.rjust(8) if b < 1e8
                                                               else f'>{a/1e3:.0f}k'.rjust(8) for a, b in
                                                               zip(LB[:-1], LB[1:]))
             + '  ' + ''.join(f'{k:>11s}' for k in SCS) + '   H1 all']
    for name, (th, thr, frac, nit, drop) in fits.items():
        lev_all, lev_drop = np.zeros(len(LB) - 1), np.zeros(len(LB) - 1)
        for v in train:
            _, _, pid, FLv = R.load(tag, v)
            u = np.unique(pid)
            L = FLv[1][u]
            lev_all += np.histogram(L, LB)[0]
            lev_drop += np.histogram(FLv[1][drop[v]], LB)[0]
        sc = []
        for vs in SCS.values():
            c2 = n = 0
            for v in vs:
                y, A, pid, _ = R.load(tag, v)
                r2 = (y - A @ th)**2
                c2 += r2[keep[v]].sum()
                n += keep[v].sum()
            sc.append(c2/n)
        c2 = n = 0
        for v in SCS['H1']:
            y, A, pid, _ = R.load(tag, v)
            c2 += ((y - A @ th)**2).sum()
            n += len(y)
        lines.append(f'{name:16s} {nit:3d} {frac*100:7.2f}%  ' + ' '.join(f'{d/max(a, 1)*100:7.2f}%' for d, a in
                                                                         zip(lev_drop, lev_all))
                     + '  ' + ''.join(f'{x:11.5f}' for x in sc) + f'   {c2/n:.5f}')
        print(lines[-1], flush=True)
    Path(f'runs/prism_multi/diff/robust_sweep_{tag}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
