"""Is there a fixed direction to the charge sharing along the detector rows?

offcentre_residuals.py: late in the ramp the off-centre visits put more charge than the model into one neighbour of
the peak row and less into the other. TOI-4010 b/c and WASP-19 b (brighter neighbour above) gain above; WASP-103
(both neighbours nearly equal, light slightly below the pixel centre) still gains above, by twice as much. The shared
law cannot say "up" from "down": every term is symmetric between the +1 and -1 row. A drift with a fixed direction
explains all four; a law tied only to where the light sits does not explain WASP-103.

Drift term, conserving: pixel p sends c s(X_p) F_p to its neighbour at +1 row (or +1 column),
   s = sum_m c_m u^m  (u = X/60 kDN, m = 1..3)  +  sum_m e_m ((X - 36 kDN)_+/14 kDN)^m  (m = 1, 2; near fill),
averaged over the group interval; net term for p: s_(p-1) F_(p-1) - s_p F_p.
Models at the 50 kDN ceiling (filled validity): M0 = fill_onset full model, M1 = M0 + row drift, M2 = M1 + column drift.
Training sets: all non-held visits without WASP-103 (and leave-one-target-out for the off-centre ones).
Scores: H1 (original validation), H2 (5 archive TRAPPIST-1), WASP-103 x3 (never trained on), off-centre visits.
  PRISM_ARCHIVE=1 python prism_multi/direction_test.py      (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/direction_test.{txt,npz}; per-visit Gram matrices cached in direction_G_50.npz
"""
import re
from pathlib import Path

import numpy as np

import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL

FL.ARCH_EXCLUDE = ('vhs1256b_03375',)                     # WASP-103 archive exposures are scored, never trained on
FL.validity = FO.validity_filled
FL.LFILL = 50e3
OUT = Path('runs/prism_multi/diff')
CACHE = OUT/'direction_G_50.npz'
D_ROW = list(range(FO.NP, FO.NP + 5))
D_COL = list(range(FO.NP + 5, FO.NP + 10))
NP = FO.NP + 10


def drift_columns(X, F):
    u = X/6e4
    g = np.maximum(X - FO.X0, 0)/FO.XW
    shapes = [u**m for m in (1, 2, 3)] + [g**m for m in (1, 2)]
    out = []
    for dr, dc in ((1, 0), (0, 1)):
        for s in shapes:
            sf = 0.5*(s[1:] + s[:-1])*F[None]                  # charge p sends to p + (dr, dc) per group
            out.append(FL.shift(sf, -dr, -dc) - sf)              # received from p - (dr, dc), minus sent
    return out


def design(P):
    dX, cols = FO.raw_columns(P)
    D = SL.whiten_ids(P, dX, cols + drift_columns(P['X'], P['F']))
    B = np.column_stack([D['y'], D['A']])
    return B.T @ B, len(D['y'])


def main():
    vf = FL.visit_files()
    cache = dict(np.load(CACHE)) if CACHE.exists() else {}
    for i, v in enumerate(sorted(vf)):
        if f'G|{v}' not in cache:
            G, n = design(JD.prepare(v, vf))
            cache[f'G|{v}'], cache[f'n|{v}'] = G, np.array(n)
            if i % 10 == 0:
                np.savez(CACHE, **cache)
                print(f'{i + 1}/{len(vf)} {v}', flush=True)
    np.savez(CACHE, **cache)
    data = {v: (cache[f'G|{v}'], int(cache[f'n|{v}'])) for v in vf}
    g = lambda vs: (sum(data[v][0] for v in vs), sum(data[v][1] for v in vs))   # noqa: E731
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    TOI = [v for v in vf if v.startswith('toi4010')]
    W19 = ['wasp19b']
    train = [v for v in vf if v not in held and v not in W103]
    SC = {'H1': [v for v in held if not new(v)], 'H2': [v for v in held if new(v)], 'WASP-103': W103,
          'TOI-4010': TOI, 'WASP-19 b': W19, 'typical train': [v for v in train if v not in TOI + W19]}
    cur = SL.C_CUR[:4]
    M0 = cur + FO.FLOW + FO.C_OR + FO.C_OC
    MODELS = {'M0 full model': M0, 'M1 + row drift': M0 + D_ROW, 'M2 + row + col drift': M0 + D_ROW + D_COL}
    TRS = {'all train (no WASP-103)': train, 'without TOI-4010': [v for v in train if v not in TOI],
           'without WASP-19 b': [v for v in train if v not in W19], 'with WASP-103': train + W103}
    lines, saved = [], {}
    lines.append(f'{len(train)} training visits; scores = chi2/n of whitened group differences (lower is better)')
    for tname, tr in TRS.items():
        lines.append(f'\n== train: {tname} ({len(tr)} visits)')
        lines.append(f'  {"model":24s}' + ''.join(f'{k:>14s}' for k in SC) + '   drift rows c1-3 e1-2 (x1e-3)')
        Gt = g(tr)[0]
        for mname, cols in MODELS.items():
            T = SL.T_of(NP, cols)
            th = T @ SL.fitG(Gt, T, np.zeros(NP))[0]
            saved[f'{tname}|{mname}'] = th
            s = ''.join(f'{SL.chiG(*g(vs), th):14.5f}' for vs in SC.values())
            lines.append(f'  {mname:24s}{s}   ' + ' '.join(f'{x*1e3:+.2f}' for x in th[D_ROW]))
            print(lines[-1], flush=True)
    lines.append('\nper visit, train = all (no WASP-103):')
    for v in W103 + TOI + W19 + SC['H1']:
        lines.append(f'  {v:32s}' + ''.join(f'{SL.chiG(*data[v], saved[f"all train (no WASP-103)|{m}"]):10.5f}'
                                            for m in MODELS))
    print('\n'.join(lines[-12:]))
    np.savez(OUT/'direction_test.npz', **saved)
    (OUT/'direction_test.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
