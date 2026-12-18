"""Per-pixel response (pixel_response_fit.py): (1) does it transfer to visits whose light sits differently in the same
pixels, and (2) what should a pixel do above the level its training light reached?

(1) Training without TOI-4010 x3 and WASP-19 b (trace 1-1.5 rows lower / higher than TRAPPIST-1: the same detector
    pixels hold the peak in one and the wing in the other); scored on them. A pixel property transfers; an effect of
    where the light sits in the pixel does not.
(2) With free per-pixel deviations the shared curve need not be the mean bright pixel (shifting the curve and every
    d_p together costs only prior on pixels whose data cannot tell), so "d_p = 0" is not neutral. Prediction modes:
      all      every trained pixel uses its own d_p at any level
      gate0    above train max + MARGIN: d_p = 0
      gatemean above train max + MARGIN: d_p = mean d of the bright, well-covered training pixels (lmax > 40 kDN)
Scores chi2/n (all pixels / pixels kept by the current best clip). Configurations from pixel_response_fit.
  PRISM_ARCHIVE=1 python prism_multi/pixel_response_transfer.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_response_transfer.txt
"""
import re
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import pixel_response_fit as PR
import residual_maps as RM
import robust_fit as RF

CONFIGS = [(3, 0.03), (3, 0.1), (4, 0.1)]
MODES = [('all', None, None), ('gate0 2k', 2e3, 'zero'), ('gatemean 2k', 2e3, 'mean'), ('gatemean 5k', 5e3, 'mean'),
         ('gatemean 10k', 10e3, 'mean')]


def resid(v, th, d, lmax, margin, fb, dmean):
    y, A, pid, FL_ = PR.load(v)
    res = y - A @ th
    if not d.shape[1]:
        return res, pid
    dd = d.copy()
    if margin is not None:
        out = (np.minimum(FL_[1], FL.LFILL) > lmax + margin) | (lmax <= 0)
        out &= FL_[0] > 20
        dd[out] = 0 if fb == 'zero' else dmean
    res = res - (A[:, PR.SH[:d.shape[1]]]*dd[pid]).sum(1)
    return res, pid


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    TOI = [v for v in vf if v.startswith('toi4010')]
    train = [v for v in vf if v not in held and v not in W103]
    TRS = {'all': train, 'no TOI-4010 / WASP-19 b': [v for v in train if v not in TOI + ['wasp19b']]}
    SCS = {'H1 T1': [v for v in held if not new(v) and v.startswith('trappist1')], 'WASP-39': ['wasp39'],
           'H2': [v for v in held if new(v)], 'WASP-103': W103, 'TOI-4010': TOI, 'WASP-19 b': ['wasp19b']}
    allv = sorted(set(sum(SCS.values(), [])))
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    T = SL.T_of(DT.NP, M2)
    th0 = RM.theta()
    thr0, drop = PR.thresholds(th0, train)
    keep = {}
    for v in allv:
        u, _, rs, Fu = RF.pixel_scores(*PR.load(v)[:3], PR.load(v)[3], th0)
        keep[v] = u[~thr0.bad(rs, Fu)]
    lines = ['scores chi2/n: all pixels / pixels kept by the current best clip; TOI-4010 and WASP-19 b are in training '
             'only for "all"']
    for tname, tr in TRS.items():
        print(f'== {tname}', flush=True)
        acc = PR.accumulate(tr, drop)
        th_b, _ = PR.solve(acc, T, 0, 1, 1)
        s2 = SL.chiG(acc['G'], acc['n'], th_b)
        lines.append(f'\n== train: {tname} ({len(tr)} visits)')
        fits = [('current best (no per-pixel)', 0, 0)] + [(f'per-pixel u^1..{S}, sigma {sg:g}', S, sg)
                                                          for S, sg in CONFIGS]
        for name, S, sg in fits:
            th, d = PR.solve(acc, T, S, sg, s2) if S else (th_b, np.zeros((PR.NPIX, 0)))
            wc = acc['lmax'] > 40e3
            dmean = d[wc].mean(0) if S else None
            if S:
                uu = 0.75
                lines.append(f'  {name}: mean d of {wc.sum()} well-covered pixels = deviation '
                             f'{sum(dm*uu**(s + 1) for s, dm in enumerate(dmean))*100:+.3f} % of Q/X at 45 kDN')
            for mname, margin, fb in (MODES if S else [('', None, None)]):
                cells = []
                for k, vs in SCS.items():
                    c2 = n = c2k = nk = 0
                    for v in vs:
                        res, pid = resid(v, th, d, acc['lmax'], margin, fb, dmean)
                        c2 += (res**2).sum()
                        n += len(res)
                        m = np.isin(pid, keep[v])
                        c2k += (res[m]**2).sum()
                        nk += m.sum()
                    cells.append(f'{k} {c2/n:.5f}/{c2k/nk:.5f}')
                lines.append(f'{name + " " + mname:46s} ' + ' | '.join(cells))
                print(lines[-1], flush=True)
    Path('runs/prism_multi/diff/pixel_response_transfer.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
