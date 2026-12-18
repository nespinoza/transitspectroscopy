"""Retrain the shared law at every ceiling with the defaults agreed on 2026-12-12.

Defaults:
  bad pixels      the per-visit pixel screen (flow_law.BAD = 'screen')
  model           fill_onset full model + row and column drift (direction_test M2)
  fit             iterative 10 sigma per-pixel clip (robust_fit), up to 15 iterations
  training        every visit except the held-out ones; WASP-103 x3 back in; the WD 1856 visits dropped (> 20 % of
                  their pixels are outliers); WASP-19 b held out as off-centre validation
  validity        filled (fill_onset.validity_filled); ceilings 38, 45, 50, 55 kDN
Scores (chi2/n of whitened group differences, all pixels / pixels kept by the clip): H1 (original TRAPPIST-1 + WASP-39
held-out visits), H2 (5 held-out archive TRAPPIST-1 visits), WASP-19 b (off-centre, held out), train. The previous
fit (fill_onset_filled_arch '+ onset rows + cols', no drift, no clip, WASP-103 out) is scored on the same sets.
  PRISM_ARCHIVE=1 python prism_multi/retrain_defaults.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/retrain_defaults.{txt,npz}; per-ceiling design caches in runs/prism_multi/diff/robust/
"""
import re
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL
import robust_fit as RF

CEILINGS = (38e3, 45e3, 50e3, 55e3)
OUT = Path('runs/prism_multi/diff')
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def tag_of(c):
    return 'screen' if c == 50e3 else f'screen_{c/1e3:.0f}k'


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    FL.validity = FO.validity_filled
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    T = SL.T_of(DT.NP, M2)
    old = np.load(OUT/'fill_onset_filled_arch.npz')
    out = {}
    for c in CEILINGS:
        FL.LFILL = c
        vf = FL.visit_files()
        tag = tag_of(c)
        log(f'\n== ceiling {c/1e3:.0f} kDN: {len(vf)} visits; building / loading designs ({tag})')
        RF.build(vf, tag)
        held = [v for v in vf if v.startswith(JD.HELD)] + ['wasp19b']
        train = [v for v in vf if v not in held]
        SCS = {'H1': [v for v in held if v.startswith(JD.HELD) and not new(v)],
               'H2': [v for v in held if new(v)], 'WASP-19 b': ['wasp19b'], 'train': train}
        th, thr, frac, nit = RF.fit(tag, train, T, True, k=10.0, maxit=15)
        out[f'{c:.0f}|M2 clip|train'] = th
        cells = []
        for k, vs in SCS.items():
            a, b, d = RF.score(tag, vs, th, thr)
            cells.append(f'{k} {a:.5f}/{b:.5f} ({d*100:.1f}%)')
        log(f'  new  [{len(train)} train visits, {frac*100:.2f} % train pixels dropped, {nit} it]  ' + ' | '.join(cells))
        key = f'{c:.0f}|+ onset rows + cols|train'
        if key in old.files:
            tho = np.zeros(DT.NP)
            tho[:FO.NP] = old[key]
            cells = []
            for k, vs in SCS.items():
                a, b, d = RF.score(tag, vs, tho, thr)
                cells.append(f'{k} {a:.5f}/{b:.5f}')
            log('  previous fit (no drift, no clip, WASP-103 out)  ' + ' | '.join(cells))
        np.savez(OUT/'retrain_defaults.npz', **out)
    (OUT/'retrain_defaults.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
