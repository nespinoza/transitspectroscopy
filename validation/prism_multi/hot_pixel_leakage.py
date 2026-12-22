"""Do the hot pixels' neighbours need a correction in the package pipeline? A hot pixel couples ~0.5 % of its charge into
each of its four neighbours (interpixel capacitance), a constant extra signal that dilutes the transit there. The research
pipeline removed it; the package subtracts the CRDS dark, which should hold it already. WASP-39 b: the leakage per
neighbour, what the dark holds there, and the depth change per column of each. From validation/."""
import glob
import os

import numpy as np
from astropy.io import fits

IPC = {(-1, 0): 0.0051, (1, 0): 0.0053, (0, -1): 0.0064, (0, 1): 0.0056}
DEPTH = 21300.
D = 'runs/wasp39/prism_chresp/'
X = np.asarray(np.load(D + 'state_exposure.npz')['median_ramp'], float)
f = os.path.expanduser('~/crds_cache/references/jwst/nirspec/jwst_nirspec_dark_0374.fits')
with fits.open(f, memmap=False) as h:
    dark = np.asarray(h['SCI'].data, float)
    print('dark', dark.shape, {k: h[0].header.get(k) for k in ('SUBSTRT1', 'SUBSTRT2', 'SUBSIZE1', 'SUBSIZE2', 'NGROUPS')})
dark = dark[0] if dark.ndim == 4 else dark
if dark.shape[-1] != 512:
    raise SystemExit('dark is not on the subarray')
K = len(X)
rate = (X[-1] - X[0])/(K - 1)
drate = (dark[K - 1] - dark[0])/(K - 1)
b = np.load(sorted(glob.glob(D + 'spec_chresp_box_seg002_00000.npz'))[0])
x, t = b['x'].astype(int), b['trace']
wl = np.full(512, np.nan); wl[x] = b['wavelengths']
tr = np.full(512, np.nan); tr[x] = t
g1 = X[1] - X[0]                                                    # unsaturated light per group
rows = np.arange(X.shape[1])[:, None]
ap = abs(rows - tr) < 10.5
hot = (drate > 100) & np.isfinite(tr)
print('hot pixels (dark > 100 DN/group):', int(hot.sum()), 'in the aperture', int((hot & ap).sum()))
tot, left = {}, {}
for r, c in zip(*np.where(hot)):
    for (dr, dc), al in IPC.items():
        rr, cc = r + dr, c + dc
        if not (0 <= rr < X.shape[1] and 0 <= cc < 512) or hot[rr, cc] or not ap[rr, cc]:
            continue
        leak = al*drate[r, c]
        # what is in the dark at the neighbour, over the typical dark of the pixels two away
        around = np.nanmedian([drate[a, d] for a in range(max(rr-3, 0), min(rr+4, 32)) for d in range(max(cc-3, 0), min(cc+4, 512))
                               if abs(a-r) + abs(d-c) > 2 and not hot[a, d]])
        held = drate[rr, cc] - around
        F = np.where(ap[:, cc] & ~hot[:, cc], g1[:, cc], 0).sum()
        tot[cc] = tot.get(cc, 0) + DEPTH*leak/F
        left[cc] = left.get(cc, 0) + DEPTH*(leak - held)/F
        if ap[r, c]:
            print(f'  hot ({r},{c}) {drate[r, c]:6.0f} DN/group, seen {rate[r, c]:6.0f} | neighbour ({rr},{cc}) {wl[cc]:.2f} um: '
                  f'leak {leak:5.2f}, in the dark {held:6.2f} DN/group; column light {F:7.0f}')
print('per column: depth made too shallow without / with the dark (ppm), largest first')
for c in sorted(tot, key=lambda c: -tot[c])[:12]:
    print(f'  col {c} {wl[c]:.2f} um  {tot[c]:6.1f}  {left[c]:6.1f}')
print(f'columns touched {len(tot)}; over all lit columns mean {sum(tot.values())/np.isfinite(tr).sum():.2f} ppm')
