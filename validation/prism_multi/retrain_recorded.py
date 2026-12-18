"""Retrain the shared law M2 on recorded levels (raw - superbias - background rows), at the 50 kDN ceiling.

Why: until 2026-12-13 every level was rebuilt from group differences, R - R0 + (R1 - R0), which puts bright pixels
2-5.5 kDN below what they recorded (flow_law.LEVELS). The curve and flow coefficients of M2 were fitted on those levels,
so they are refitted here on the recorded ones. Same defaults as retrain_defaults.py (pixel screen, M2 = fill_onset
full model + row and column drift, iterative 10 sigma per-pixel clip, the same training / held-out visits).

Scores (chi2/n of whitened group differences, all pixels / pixels kept by the clip) for the new fit, and for the
rebuilt-level fit (retrain_defaults.npz) applied to the recorded levels, which is what flag_pipeline_levels.py tested.
The data are the same group differences, but the ceiling now acts on recorded levels, so a few more near-fill group
differences are left out than in retrain_defaults.txt.
  PRISM_ARCHIVE=1 python prism_multi/retrain_recorded.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/retrain_recorded.{txt,npz}; design cache runs/prism_multi/diff/robust/screen_rec/
"""
import os
import re
from pathlib import Path

os.environ.setdefault('PRISM_LEVELS', 'recorded')

import numpy as np  # noqa: E402

import direction_test as DT  # noqa: E402
import fill_onset as FO  # noqa: E402
import flow_law as FL  # noqa: E402
import joint_depletion as JD  # noqa: E402
import joint_shared_law as SL  # noqa: E402
import robust_fit as RF  # noqa: E402

OUT = Path('runs/prism_multi/diff')
TAG = 'screen_rec'
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def main():
    assert FL.LEVELS == 'recorded'
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    FL.validity = FO.validity_filled
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    M2 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC + DT.D_ROW + DT.D_COL
    T = SL.T_of(DT.NP, M2)
    c = 50e3
    FL.LFILL = c
    vf = FL.visit_files()
    log(f'== recorded levels, ceiling {c/1e3:.0f} kDN: {len(vf)} visits; building / loading designs ({TAG})')
    RF.build(vf, TAG)
    held = [v for v in vf if v.startswith(JD.HELD)] + ['wasp19b']
    train = [v for v in vf if v not in held]
    SCS = {'H1': [v for v in held if v.startswith(JD.HELD) and not new(v)],
           'H2': [v for v in held if new(v)], 'WASP-19 b': ['wasp19b'], 'train': train}
    th, thr, frac, nit = RF.fit(TAG, train, T, True, k=10.0, maxit=15)
    np.savez(OUT/'retrain_recorded.npz', **{f'{c:.0f}|M2 clip|train': th})
    cells = []
    for k, vs in SCS.items():
        a, b, d = RF.score(TAG, vs, th, thr)
        cells.append(f'{k} {a:.5f}/{b:.5f} ({d*100:.1f}%)')
    log(f'  refit on recorded levels [{len(train)} train visits, {frac*100:.2f} % train pixels dropped, {nit} it]  '
        + ' | '.join(cells))
    old = np.load(OUT/'retrain_defaults.npz')[f'{c:.0f}|M2 clip|train']
    cells = []
    for k, vs in SCS.items():
        a, b, d = RF.score(TAG, vs, old, thr)
        cells.append(f'{k} {a:.5f}/{b:.5f}')
    log('  rebuilt-level fit read at recorded levels  ' + ' | '.join(cells))
    x = np.linspace(5e3, 50e3, 10)
    import transit_test_bestmodel as TB
    for name, t_ in (('recorded fit', th), ('rebuilt fit', old)):
        log(f'  curve 1 + c(X) at {", ".join(f"{v/1e3:.0f}" for v in x)} kDN, {name}: '
            + ' '.join(f'{1 + v:.4f}' for v in TB.curve([float(q) for q in t_[:6]], x)))
    (OUT/'retrain_recorded.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
