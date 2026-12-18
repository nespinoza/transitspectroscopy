"""Which training-set change made the 50 kDN held-out score worse? (retrain_defaults.py vs robust_fit.py)

robust_fit / pixel_response_fit (WASP-103 out, WASP-19 b and WD 1856 in training): H1 0.00678; retrain_defaults
(WASP-103 in, WASP-19 b held out, WD 1856 dropped): H1 0.00719. Same model (drift M2), screen, 10 sigma clip, 50 kDN
design cache; one change at a time. Scores chi2/n all pixels / clipped on H1, H2, WASP-19 b, WASP-103.
  PRISM_ARCHIVE=1 python prism_multi/retrain_ablation.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/retrain_ablation.txt
"""
import re
from pathlib import Path

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import robust_fit as RF


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    WD = [v for v in vf if v.startswith('wd1856534')]
    base = [v for v in vf if v not in held]
    SCS = {'H1': [v for v in held if not new(v)], 'H2': [v for v in held if new(v)], 'WASP-19 b': ['wasp19b'],
           'WASP-103': W103}
    VARIANTS = {
        'A morning: no WASP-103; WASP-19 b, WD in': [v for v in base if v not in W103],
        'B + WASP-103': base,
        'C + WASP-103 - WD': [v for v in base if v not in WD],
        'D + WASP-103 - WASP-19 b': [v for v in base if v != 'wasp19b'],
        'E defaults: + WASP-103 - WD - WASP-19 b': [v for v in base if v not in WD and v != 'wasp19b'],
        'F no WASP-103, - WD - WASP-19 b': [v for v in base if v not in W103 + WD and v != 'wasp19b'],
    }
    T = SL.T_of(DT.NP, SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL)
    lines = ['50 kDN, drift model, screen, 10 sigma clip; chi2/n all pixels / clipped; * = in that training set']
    for name, tr in VARIANTS.items():
        th, thr, frac, nit = RF.fit('screen', tr, T, True, k=10.0, maxit=15)
        cells = []
        for k, vs in SCS.items():
            a, b, _ = RF.score('screen', vs, th, thr)
            cells.append(f'{k}{"*" if set(vs) & set(tr) else ""} {a:.5f}/{b:.5f}')
        lines.append(f'{name:42s} ({len(tr)} visits, {nit} it) ' + ' | '.join(cells))
        print(lines[-1], flush=True)
    Path('runs/prism_multi/diff/retrain_ablation.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
