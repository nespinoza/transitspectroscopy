"""E2 follow-up: does the zero point drift through a visit? Per block, the linearised column sum at
read 0 minus what its later reads extrapolate to, in columns that never approach full: a real
dimming cancels, an additive offset does not. Its transit-shaped part, and depths once it is
removed. Run from validation/.
"""

import sys, json

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

D = 'runs/prism_multi/means'
EDGES = np.round(np.arange(0.60, 4.3201, 0.08), 2)
L = C.own_curve('lamp')
for t in ('wasp39', 'trappist1a', 'trappist1b', 'trappist1c', 'trappist1d'):
    ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS[t], D)
    use = first >= 500
    ramps, times = ramps[use], times[use]
    med = np.median(ramps, axis=0)
    rsel = np.abs(rows - 15) <= 5
    q = np.concatenate(
        [
            L(ramps[ch])[:, :, rsel].sum(2)
            for ch in np.array_split(np.arange(len(ramps)), max(1, len(ramps) // 100))
        ]
    )
    peak = med[-1, rsel].max(0)
    sel = (peak < 35e3) & (peak > 3e3) & (cols > 30)
    K = q.shape[1]
    tt = np.arange(1, K + 1.0)
    A = np.stack([tt[1:], np.ones(K - 1)], 1)
    P = np.linalg.pinv(A)
    # intercept of a line through reads 1..K-1 per block and column: the zero level plus light*0
    icpt = np.einsum('rk,bkc->brc', P, q[:, 1:][:, :, sel])[:, 1]
    icpt0 = icpt - np.median(icpt, axis=0)
    z = np.median(icpt0, axis=1)
    orb = {'wasp39': dict(per=4.0552842, a=11.39, inc=87.7369)}.get(t, dict(per=10.0))
    res = (
        C.run(t, None, directory=D, free_ld=(t != 'wasp39'), quiet=True, skip=500, edges=EDGES)
        if False
        else None
    )
    x = (times - times.mean()) / (times.max() - times.min())
    white = q[:, 0][:, (cols > 40) & (cols < 200)].sum(1)
    orbit = dict(C.ORBITS.get(t, {}), per=C.PERIODS.get(t, 10.0))
    o = C.fit_white(white, times, orbit, 0.2, 0.3, 1)
    s = C.transit_model(times, o['t0'], o['rp'], orbit['per'], o['a'], o['inc'], 0.2, 0.3)
    design = np.column_stack([np.ones_like(x), x, x**2, (1 - s) / (1 - s).max()])
    coef = np.linalg.lstsq(design, z, rcond=None)[0]
    e = z - design @ coef
    cov = np.linalg.inv(design.T @ design) * np.var(e)
    print(
        f'{t:11s} columns {sel.sum():3d}; zero level through the visit: rms per block '
            f'{z.std():5.1f} DN (column sum), '
        f'transit-shaped part {coef[3]:+6.2f} +- {np.sqrt(cov[3, 3]):.2f} DN per column sum, '
        f'{coef[3] / rsel.sum():+.3f} DN per pixel; slope over the visit {coef[1]:+.1f}; '
            f'typical first read '
        f'of core column {np.median(q[:, 0][:, (cols > 100) & (cols < 130)]):.0f}',
        flush=True,
    )
    np.save(f'runs/prism_multi/brainstorm/zero_{t}.npy', np.c_[times, z])
