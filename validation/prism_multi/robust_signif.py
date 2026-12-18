"""Is clipping at K = 8 significantly better than K = 10? (M2, 50 kDN, bad pixels from PRISM_BAD.)
1. per held-out visit: chi2/n on the pixels the K = 10 fit keeps, for both fits; paired differences and sign counts.
2. bootstrap over training visits (200 resamples with replacement), each cut's converged drop list held fixed (the
   clipping is not redone per resample); refit from per-visit clean Gram matrices, score the held-out groups.
  PRISM_ARCHIVE=1 python prism_multi/robust_signif.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/robust_signif_<bad>.txt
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

NB = 200


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    R.KEEP_IN_MEMORY = True
    tag = FL.BAD
    vf = FL.visit_files()
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    train = [v for v in vf if v not in held and v not in W103]
    SCS = {'H1': [v for v in held if not new(v)], 'H2': [v for v in held if new(v)], 'WASP-103': W103,
           'TOI-4010': [v for v in vf if v.startswith('toi4010')], 'WASP-19 b': ['wasp19b']}
    T = SL.T_of(DT.NP, SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL)
    res = {}
    for k in (10, 8):
        o = {}
        th, thr, frac, nit = R.fit(tag, train, T, True, k=k, maxit=15, out=o)
        Gv = {}
        for v in train:
            y, A, pid, _ = R.load(tag, v)
            Gv[v] = R.gram(y, A, ~np.isin(pid, o['drop'][v]))[0]
        res[k] = dict(th=th, thr=thr, G=Gv)
    keep, Gh = {}, {}
    for vs in SCS.values():
        for v in vs:
            y, A, pid, FLv = R.load(tag, v)
            u, inv, r, Fu = R.pixel_scores(y, A, pid, FLv, res[10]['th'])
            keep[v] = ~res[10]['thr'].bad(r, Fu)[inv]
            Gh[v] = R.gram(y, A, keep[v])
    chi = lambda v, th: SL.chiG(Gh[v][0], Gh[v][1], th)                       # noqa: E731
    lines = ['per held-out visit, chi2/n on the K = 10 kept pixels:  K=10   K=8   change']
    allv = [v for vs in SCS.values() for v in vs]
    d = []
    for v in allv:
        a, b = chi(v, res[10]['th']), chi(v, res[8]['th'])
        d.append(b/a - 1)
        lines.append(f'  {v:32s} {a:.5f} {b:.5f} {d[-1]*100:+6.2f} %')
    d = np.array(d)
    for name, vs in SCS.items():
        m = np.array([v in vs for v in allv])
        lines.append(f'  {name:10s}: K=8 better in {np.sum(d[m] < 0)}/{m.sum()} visits, mean change {d[m].mean()*100:+.2f} %')
    rng = np.random.default_rng(1)
    boot = {k: [] for k in SCS}
    for b in range(NB):
        idx = rng.integers(0, len(train), len(train))
        ths = {}
        for k in (10, 8):
            G = sum(res[k]['G'][train[i]] for i in idx)
            ths[k] = T @ SL.fitG(G, T, np.zeros(DT.NP))[0]
        for name, vs in SCS.items():
            c = [sum(Gh[v][0] for v in vs), sum(Gh[v][1] for v in vs)]
            boot[name].append(SL.chiG(c[0], c[1], ths[8])/SL.chiG(c[0], c[1], ths[10]) - 1)
    lines.append(f'\nbootstrap over training visits ({NB}): change K=8 vs K=10 in each held-out set, median and 68 / 95 % ranges')
    for name in SCS:
        x = np.array(boot[name])*100
        lines.append(f'  {name:10s} {np.median(x):+6.2f} %   68% [{np.percentile(x, 16):+6.2f}, {np.percentile(x, 84):+6.2f}]   '
                     f'95% [{np.percentile(x, 2.5):+6.2f}, {np.percentile(x, 97.5):+6.2f}]   P(K=8 better) {np.mean(x < 0):.2f}')
    print('\n'.join(lines))
    Path(f'runs/prism_multi/diff/robust_signif_{tag}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
