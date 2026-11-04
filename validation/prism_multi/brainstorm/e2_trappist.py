"""E2: TRAPPIST-1 visits in hand with the conservation estimator (clipped-mean blocks). Truth-free
paired test: depth from all usable reads against depth from reads below a lower limit, same
visit, in the saturated band and outside. Then the spectrum per visit and the repeatability
between visits of the same planet. Run from validation/.
"""

import sys, json

import numpy as np

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

B = 'runs/prism_multi/brainstorm/'
D = 'runs/prism_multi/means'
EDGES = np.round(np.arange(0.60, 4.3201, 0.08), 2)
out = {}
for t in ('trappist1a', 'trappist1b', 'trappist1c', 'trappist1d'):
    res = {}
    for xmax, sig in ((53e3, 27.9), (46e3, 27.9), (30e3, 27.9), (53e3, 1e6)):
        res[(xmax, sig)] = C.run(
            t,
            None,
            xmax=xmax,
            sigma_reset=sig,
            directory=D,
            quiet=True,
            free_ld=True,
            edges=EDGES,
            skip=500,
        )
    r = res[(53e3, 27.9)]
    orb = json.loads(str(r['orbit']))
    dur = np.degrees(
        np.arcsin(np.sqrt(1 - (orb['a'] * np.cos(np.radians(orb['inc']))) ** 2) / orb['a'])
    )
    c = r['centres']
    print(
        f"{t}: {len(r['times'])} blocks, orbit {orb}, median reads {np.nanmedian(r['mean_reads'][(c > 1) & (c < 1.3)])}, tau {r['tau']:.4f}"
    )
    w = {
        '0.6-1.0': (c > 0.6) & (c < 1.0),
        '1.0-1.32 (saturated)': (c >= 1.0) & (c < 1.32),
        '1.32-1.8': (c >= 1.32) & (c < 1.8),
        '1.8-3': (c >= 1.8) & (c < 3.0),
        '3-4.3': (c >= 3) & (c < 4.3),
    }
    for name, m in w.items():
        txt = []
        for (xmax, sig), q in res.items():
            d = q['depth'][m] / q['kappa'][m]
            e = q['error'][m]
            txt.append(
                f'{xmax / 1e3:.0f}k{"" if sig < 100 else " slopes"}: '
                    f'{1e6 * np.average(d, weights=1 / e**2):6.0f} +- '
                        f'{1e6 / np.sqrt(np.sum(1 / e**2)):3.0f}'
            )
        print(f'   {name:22s} ' + ' | '.join(txt))
    # scatter of the bins about a smooth curve
    m = (c > 0.7) & (c < 4.3)
    y = 1e6 * r['depth'][m] / r['kappa'][m]
    s = y - np.polyval(np.polyfit(c[m], y, 5), c[m])
    print(
        f'   bins 0.08 um, about a quintic: rms {s.std():.0f}, median error '
            f'{1e6 * np.median(r["error"][m]):.0f}; '
        f'saturated band rms {s[(c[m] > 1.0) & (c[m] < 1.32)].std():.0f}'
    )
    out[t] = r['depth'] / r['kappa']
    out[t + '_err'] = r['error']
    out[t + '_depth_raw'] = r['depth']
np.savez(B + 'e2_trappist.npz', edges=EDGES, centres=r['centres'], **out)
