"""Does the two-read column pattern scale with transit depth? WASP-39 and WASP-6 define the shared pattern
in columns 89-121; TOI-4010 has the same reads there and a much shallower transit. The ratio
cov(TOI, WASP-39)/cov(WASP-6, WASP-39) is not biased by noise in the visits; compared with the depth ratio
(a fractional response error) and with 1 (a pattern fixed in ppm). Run from validation/.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import prism_colsum_lc as C  # noqa: E402

wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
z = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
cols = z['wasp39_cols']
sel = np.nonzero((cols >= 89) & (cols < 121))[0]
pat = lambda y: 1e6 * (y - median_filter(np.nan_to_num(y, nan=np.nanmedian(y)), 13, mode='nearest'))
p39 = pat(z['wasp39_col'][:, 0] / z['wasp39_k'])[sel]
p6 = pat(z['wasp6_col'][:, 0] / z['wasp6_k'])[sel]
d39 = np.nanmedian(z['wasp39_col'][sel, 0])
d6 = np.nanmedian(z['wasp6_col'][sel, 0])
pts, errs, deps = [], [], []
for t in ('toi4010', 'toi4010b'):  # toi4010c: fit fails, unphysical depth
    r = C.run(t, None, quiet=True)
    orb = json.loads(str(r['orbit']))
    wl, kk = r['wl'], r['resp_a'] / r['resp_b']
    per = C.PERIODS[t]
    y = np.full((len(wl), 2), np.nan)
    for j in np.nonzero((cols >= 76) & (cols < 134))[0]:
        q1, q2 = (np.interp(wl[j], wide['centres'][ok], wide[n][ok]) for n in ('q1', 'q2'))
        y[j] = C.fit_bin(r['flux'][:, j].astype(float), r['times'], orb, per, q1, q2, 1)[:2]
    d = np.nanmedian(y[sel, 0])
    pts.append(pat(y[:, 0] / kk)[sel])
    errs.append(1e6 * np.nanmedian(y[sel, 1]))
    deps.append(d)
    print(
        f'{t}: depth {1e6 * d:.0f} ppm, white rp^2 {1e6 * orb["rp"] ** 2:.0f}, period {per}, noise per column {errs[-1]:.0f}, pattern rms {pts[-1].std():.0f}, r with WASP-39 {np.corrcoef(pts[-1], p39)[0, 1]:+.2f}, with WASP-6 {np.corrcoef(pts[-1], p6)[0, 1]:+.2f}',
        flush=True,
    )
w = 1 / np.array(errs) ** 2
pT = (np.array(pts) * w[:, None]).sum(0) / w.sum()
dT = (np.array(deps) * w).sum() / w.sum()
eT = 1 / np.sqrt(w.sum())
print(
    f'stack: depth {1e6 * dT:.0f} ppm, noise {eT:.0f}, pattern rms {pT.std():.0f}; r with WASP-39 {np.corrcoef(pT, p39)[0, 1]:+.2f}, with WASP-6 {np.corrcoef(pT, p6)[0, 1]:+.2f}; WASP-39 v WASP-6 {np.corrcoef(p39, p6)[0, 1]:+.2f}'
)
cv = lambda a, b: np.cov(a, b)[0, 1]
est = lambda a, b, c: 0.5 * (cv(a, b) / cv(c, b) + cv(a, c) / cv(b, c))
rng = np.random.default_rng(4)
n = len(sel)
boot = []
for _ in range(5000):
    i = rng.integers(0, n, n)
    if cv(p6[i], p39[i]) > 500:
        boot.append(est(pT[i], p39[i], p6[i]))
boot = np.array(boot)
print(
    f'amplitude ratio, TOI-4010 pattern over the shared pattern: {est(pT, p39, p6):+.2f}, bootstrap 16-84% {np.percentile(boot, 16):+.2f} {np.percentile(boot, 84):+.2f}; 2.5-97.5% {np.percentile(boot, 2.5):+.2f} {np.percentile(boot, 97.5):+.2f}'
)
print(f'expected: fractional error {dT / np.mean([d39, d6]):.2f}; fixed in ppm 1.00')
print(
    f'shared pattern rms from cov(WASP-39, WASP-6): {np.sqrt(max(cv(p39, p6), 0)):.0f} ppm; so TOI-4010 in ppm if fixed: same; if fractional: {np.sqrt(max(cv(p39, p6), 0)) * dT / np.mean([d39, d6]):.0f}'
)
