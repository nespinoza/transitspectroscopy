"""How the light sensitivity of migration depends on fill: data vs model, per visit.

Uses the patch arrays written by alam_residual_maps.py (model already matched to each visit's low-level depth).
For each visit, group 3-5 and column, the change of the Alam residual between deep transit and out of transit,
divided by the depth, s = [r(in) - r(out)]/D (DN per unit fractional dimming), for the core (brightest row),
the two rows next to it (summed) and the column (rows 11-19). The x axis is the core's level extrapolated from
groups 1-2 to the end of the group, which keeps going past full well (how early the core filled).
  python prism_multi/fill_onset_shape.py D1      (from validation/)
Output: prism_multi/doc/pixel/fill_onset_shape_<tag>.png; runs/prism_multi/pixel/fill_onset_shape_<tag>.txt
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TAG = sys.argv[1]
OUT, DOC = Path('runs/prism_multi/pixel'), Path('prism_multi/doc/pixel')
z = np.load(OUT/f'alam_maps_{TAG}.npz')
rows = z['rows']
RSEL = (rows >= 11) & (rows <= 19)
NAME = {'trappist1a': 'TRAPPIST-1 o001', 'trappist1new': 'TRAPPIST-1 o013', 'wasp39': 'WASP-39'}
COL = {'trappist1a': 'C0', 'trappist1new': 'C3', 'wasp39': 'C2'}
E = np.arange(20e3, 100e3, 5e3)
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for k in z['visits']:
    Xo, dr, sig, mdr, D = z[f'{k}_Xo'], z[f'{k}_dr'], z[f'{k}_sig'], z[f'{k}_mdr'], float(z[f'{k}_Dd'])
    ng, NC = Xo.shape[0], Xo.shape[2]
    j = np.arange(NC)
    Q = {'core (brightest row)': [], 'the two rows next to it': [], 'column (rows 11-19)': []}
    for g in range(2, ng):
        ib = np.argmax(Xo[g], 0)
        L = Xo[0][ib, j] + g*(Xo[1][ib, j] - Xo[0][ib, j])
        e = [np.clip(ib + o, 0, len(rows) - 1) for o in (-1, 1)]
        Q['core (brightest row)'].append((L, dr[g][ib, j], mdr[g][ib, j], sig[g][ib, j]))
        Q['the two rows next to it'].append((L, sum(dr[g][i, j] for i in e), sum(mdr[g][i, j] for i in e),
                                             np.sqrt(sum(sig[g][i, j]**2 for i in e))))
        Q['column (rows 11-19)'].append((L, dr[g][RSEL].sum(0), mdr[g][RSEL].sum(0),
                                         np.sqrt((sig[g][RSEL]**2).sum(0))))
    log(f'\n{NAME[k]} (depth {D*1e6:.0f} ppm): s = [r(in)-r(out)]/D in kDN per unit dimming, by extrapolated core level')
    for a, (q, v) in zip(ax, Q.items()):
        L, d, m, s = (np.concatenate([p[i] for p in v])/D for i in range(4))
        L = L*D
        B = []
        for lo, hi in zip(E[:-1], E[1:]):
            t = (L >= lo) & (L < hi)
            if t.sum() < 3:
                continue
            r = m[t] - d[t]
            B.append((0.5*(lo + hi), d[t].mean(), m[t].mean(), r.mean(),
                      max(np.std(r), np.sqrt(np.mean(s[t]**2)))/np.sqrt(t.sum()), t.sum()))
        B = np.array(B)
        log(f'  {q}: ' + ' '.join(f'[{b[0]/1e3:.0f}k n{int(b[5])}: data {b[1]/1e3:+.1f} model {b[2]/1e3:+.1f} '
                                  f'{b[3]/b[4]:+.1f}s]' for b in B))
        a.errorbar(B[:, 0]/1e3, B[:, 1]/1e3, B[:, 4]/1e3, fmt='o-', c=COL[k], ms=3, lw=1.2, label=f'{NAME[k]} data')
        a.plot(B[:, 0]/1e3, B[:, 2]/1e3, '--', c=COL[k], lw=1.2, label=f'{NAME[k]} model')
        a.set_title(q, fontsize=10)
        a.axvline(55, c='0.7', ls=':', lw=0.8)
        a.axhline(0, c='0.85', lw=0.6)
        a.set_xlabel('core level extrapolated from groups 1-2 (kDN)')
ax[0].set_ylabel('[r(in) - r(out)] / depth  (kDN)')
ax[0].legend(fontsize=7)
fig.suptitle('Change of the departure from the groups 1-2 line between transit and out of transit, per unit '
             'depth (model matched to each visit\'s low-level depth; dotted: full well)', fontsize=10)
fig.savefig(DOC/f'fill_onset_shape_{TAG}.png', dpi=130, bbox_inches='tight')
(OUT/f'fill_onset_shape_{TAG}.txt').write_text('\n'.join(lines) + '\n')
