"""Plain check of the shifts along the dispersion: the column of the sharp blue rise and of the flux
peak in each visit, and the shift measured separately in two independent column ranges."""

import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_trappist as T

OUT = T.OUT
sh = json.load(open(OUT / 'shifts.json'))
allv = T.load_visits()
ref = None
grid = np.arange(-7, 7.01, 0.05)
for ex, v in allv.items():
    m = np.median(v['flux'], axis=0).astype(float)
    lm = np.log(np.maximum(m, 1.0))
    x = np.arange(len(m), dtype=float)
    if ref is None:
        ref = lm.copy()
    out = []
    for lo, hi in ((70, 150), (150, 300)):
        sel = (v['cols'] > lo) & (v['cols'] < hi) & (m > 500)
        cost = [
            np.median(
                np.abs(
                    (np.interp(x + g, x, lm) - ref)[sel]
                    - np.median((np.interp(x + g, x, lm) - ref)[sel])
                )
            )
            for g in grid
        ]
        out.append(grid[int(np.argmin(cost))])
    half = m.max() / 2
    rise = v['cols'][np.argmax(m > half)]
    print(
        f"{ex[:11]} shift all {sh[ex]:+.2f}; cols 70-150 {out[0]:+.2f}, 150-300 {out[1]:+.2f}; half-peak rise at col {rise}, peak col {v['cols'][np.argmax(m)]}, peak {m.max():.0f}"
    )
