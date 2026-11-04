"""Where does the scatter between TRAPPIST-1 transits come from? (1) Fake transits: the shape of b or e at
times with no transit, fitted in the band light curves together with the real events: their scatter is the
time-correlated noise of the visit, whatever its origin, with no transit involved. (2) Shift of the
spectrum along the dispersion between visits, and the colour corrected for it. (3) Slopes against
zero point. Run from validation/ after prism_trappist.py.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_trappist as T  # noqa: E402
import prism_colsum_lc as C  # noqa: E402

OUT = T.OUT
import prism_colsum_lc as C2  # noqa: E402

# (2) shift along the dispersion
ref = None
shifts, cols_out = {}, {}
allv = T.load_visits()
for v_ in allv.values():
    pass
from scipy.optimize import minimize_scalar

for ex, v in allv.items():
    m = np.nanmedian(v['flux'], axis=0).astype(float)
    if ref is None:
        ref = np.log(np.maximum(m, 1.0))
    x = np.arange(len(m), dtype=float)
    sel = (v['cols'] > 70) & (v['cols'] < 300) & (m > 500)

    def cost(s):
        a = np.interp(x + s, x, np.log(np.maximum(m, 1.0)))
        return np.median(np.abs((a - ref)[sel] - np.median((a - ref)[sel])))

    grid_s = np.arange(-7, 7.01, 0.05)
    shifts[ex] = float(grid_s[np.argmin([cost(g_) for g_ in grid_s])])
sv = np.array(list(shifts.values()))
print(
    'shift of the spectrum along the dispersion between visits, columns: rms',
    round(float(sv.std()), 3),
    'range',
    round(float(sv.min()), 2),
    round(float(sv.max()), 2),
)
for ex, s in shifts.items():
    print(f'   {ex} {s:+.3f}  centroid {allv[ex]["centroid"]:.3f}')
json.dump(shifts, open(OUT / 'shifts.json', 'w'), indent=1)
