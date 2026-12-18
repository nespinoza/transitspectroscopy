"""Split the per-pixel response deviation into a smooth part (along the row) and the pixel-to-pixel remainder, and test
which part transfers to visits whose light sits in different rows.

pixel_response_transfer.py: trained without TOI-4010 / WASP-19 b, the per-pixel model makes both WORSE (while it
cuts the held-out TRAPPIST-1 chi2 by ~70 %), and the mean deviation of the core pixels is +1.6..3.9 % at 45 kDN: the
joint fit moves the shared curve and lets "peak-row pixels" be a group of their own. Two things may be mixed:
  smooth   d_s(p) = running median of d along the pixel's row (+-W columns, trained pixels): what changes slowly
           with column, i.e. with where the pixel sits in the light profile (geometry, not the pixel)
  pixel    d_p - d_s(p): the column-to-column pattern (sign changes from one column to the next)
Predictions (train = no TOI-4010 / WASP-19 b; TOI-4010, WASP-19 b, WASP-103, H1, H2 out of sample):
  baseline                 current best, refit on this training set
  joint, full d            joint theta + d (all levels)
  baseline + pixel part    baseline theta + (d - d_s), only up to the pixel's training level + 5 kDN
  baseline + pixel part, all levels
  joint + smooth part      joint theta + d_s
  PRISM_ARCHIVE=1 python prism_multi/pixel_response_split.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_response_split.txt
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

CONFIGS = [(2, 0.03), (3, 0.03), (3, 0.1)]
W = 3
MARGIN = 5e3


def smooth(d, trained):
    out = np.zeros_like(d)
    D = np.where(trained[:, None], d, np.nan).reshape(24, 512, -1)
    st = np.stack([np.roll(D, s, axis=1) for s in range(-W, W + 1)])
    with np.errstate(all='ignore'):
        m = np.nanmedian(st, 0)
    m = np.nan_to_num(m).reshape(-1, d.shape[1])
    out[trained] = m[trained]
    return out


def resid(v, th, d, lmax=None):
    y, A, pid, FL_ = PR.load(v)
    res = y - A @ th
    if d is None or not d.shape[1]:
        return res, pid
    dd = d
    if lmax is not None:
        dd = d*(np.minimum(FL_[1], FL.LFILL) <= lmax + MARGIN)[:, None]
    return res - (A[:, PR.SH[:d.shape[1]]]*dd[pid]).sum(1), pid


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    TOI = [v for v in vf if v.startswith('toi4010')]
    train = [v for v in vf if v not in held and v not in W103 and v not in TOI + ['wasp19b']]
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
    acc = PR.accumulate(train, drop)
    th_b, _ = PR.solve(acc, T, 0, 1, 1)
    s2 = SL.chiG(acc['G'], acc['n'], th_b)
    trained = acc['lmax'] > 0
    lines = [f'train: {len(train)} visits (no TOI-4010 / WASP-19 b / WASP-103 / held); scores chi2/n all pixels / pixels '
             f'kept by the current best clip']

    def row(name, th, d, lmax=None):
        cells = []
        for k, vs in SCS.items():
            c2 = n = c2k = nk = 0
            for v in vs:
                res, pid = resid(v, th, d, lmax)
                c2 += (res**2).sum()
                n += len(res)
                m = np.isin(pid, keep[v])
                c2k += (res[m]**2).sum()
                nk += m.sum()
            cells.append(f'{k} {c2/n:.5f}/{c2k/nk:.5f}')
        lines.append(f'{name:52s} ' + ' | '.join(cells))
        print(lines[-1], flush=True)

    row('baseline (current best, this training set)', th_b, None)
    for S, sg in CONFIGS:
        th, d = PR.solve(acc, T, S, sg, s2)
        ds = smooth(d, trained)
        dp = d - ds
        lines.append(f'\n-- per-pixel u^1..{S}, sigma {sg:g}: rms over bright trained pixels (lmax > 30 kDN) of the '
                     f'deviation at 45 kDN: full {np.sqrt(np.mean(dev(d)[acc["lmax"] > 30e3]**2)):.3f} %, smooth '
                     f'{np.sqrt(np.mean(dev(ds)[acc["lmax"] > 30e3]**2)):.3f} %, pixel part '
                     f'{np.sqrt(np.mean(dev(dp)[acc["lmax"] > 30e3]**2)):.3f} %')
        row('  joint, full d', th, d)
        row('  baseline + pixel part (to training level + 5k)', th_b, dp, acc['lmax'])
        row('  baseline + pixel part (all levels)', th_b, dp)
        row('  joint + smooth part', th, ds)
    Path('runs/prism_multi/diff/pixel_response_split.txt').write_text('\n'.join(lines) + '\n')


def dev(d, u=0.75):
    return sum(d[:, s]*u**(s + 1) for s in range(d.shape[1]))*100


if __name__ == '__main__':
    main()
