"""Do per-pixel curves from the lamp remove the column pattern in WASP-39 b? The lamp reaches only about
22 kDN in columns 90-120, so above that this is an extrapolation: a second power per pixel (and a third
where the lamp reaches 35 kDN). Compares the per-column factor and the residual against SOSS, by read
count. Run from validation/.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
import prism_colsum_lc as C  # noqa: E402
import soss_fine as S  # noqa: E402

T = 'runs/prism_multi/brainstorm/'
d = np.load(T + 'lamp_meds.npz')
e = np.load(T + 'lamp_own_curve.npy')
SC = 6e4
L0 = lambda x: (x / SC + sum(c * (x / SC) ** (n + 2) for n, c in enumerate(e))) * SC
EPOCHS = ('2024', '2025', '2026')
K, NR, NC = d['2024'].shape


def fit_pixels(m, skip=3):
    """Per pixel: (a, b) with L_p(x) = L(x) + SC*(a u^2 + b u^3); b = 0 unless the lamp reaches 35 kDN."""
    rate0 = (m[10] - m[0]) / 10
    x = np.maximum(m - m[0] + rate0, 0.0)
    y = L0(x)
    t = np.arange(K, dtype=float)
    a, b, reach = np.zeros((NR, NC)), np.zeros((NR, NC)), x[-1].copy()
    for r in range(NR):
        for c in range(NC):
            if reach[r, c] < 8e3:
                continue
            u = x[skip:, r, c] / SC
            terms = [np.ones(K - skip), t[skip:], u**2 * SC]
            if reach[r, c] > 35e3:
                terms.append(u**3 * SC)
            co = np.linalg.lstsq(np.stack(terms, 1), y[skip:, r, c], rcond=None)[0]
            a[r, c] = -co[2]
            b[r, c] = -co[3] if reach[r, c] > 35e3 else 0.0
    return a, b, reach


a_e = [fit_pixels(d[k].astype(float))[:2] for k in EPOCHS]
a, b, reach = fit_pixels(np.mean([d[k] for k in EPOCHS], axis=0).astype(float))
s = (np.arange(10, 21)[:, None], np.arange(89, 122)[None])
u = 4e4 / SC
dep = [SC * (x[0] * u**2 + x[1] * u**3) for x in a_e]
g = reach[s] > 8e3
print(
    f'columns 89-121, rows 10-20: lamp reach median {np.median(reach[s]):.0f} DN; departure at 40 kDN (extrapolated) sd {1e2 * np.std(dep[0][s][g]) / 4e4:.2f}%, '
    f'r 2024-2026 {np.corrcoef(dep[0][s][g], dep[2][s][g])[0, 1]:+.2f}'
)
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
fine = np.load(S.OUT)['fine']
out = {}
for label, use_pixels, scale in (('shared curve', False, 0.0), ('per-pixel curves', True, 1.0)):
    orig = C.own_curve
    if use_pixels:
        _, _, _, rows, cols, _ = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
        A = a[np.ix_(rows, cols)] * scale
        B = b[np.ix_(rows, cols)] * scale

        def own(*_, **__):
            def lin(x):
                x = np.asarray(x, float)
                un = x / SC
                return L0(x) + SC * (A * un**2 + B * un**3)

            return lin

        C.own_curve = own
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
    C.own_curve = orig
    orb = json.loads(str(r['orbit']))
    wl, reads, kk = r['wl'], r['reads'], r['resp_a'] / r['resp_b']
    use = np.nonzero((wl > 0.86) & (wl < 2.06) & np.isfinite(r['flux'][0]))[0]
    tr = np.array(
        [
            S.truth_for_bins(
                np.array([wl[j] - 1e-3, wl[j] + 1e-3]), wl, np.eye(len(wl))[j], 2.0, fine
            )[0]
            for j in use
        ]
    )
    dd = np.array(
        [
            C.fit_bin(
                r['flux'][:, j].astype(float),
                r['times'],
                orb,
                C.ORBITS['wasp39']['per'],
                np.interp(wl[j], wide['centres'][ok], wide['q1'][ok]),
                np.interp(wl[j], wide['centres'][ok], wide['q2'][ok]),
                1,
            )[:2]
            for j in use
        ]
    )
    W = wl[use]
    cub = lambda y: y - np.polyval(np.polyfit(W, y, 3), W)
    raw = cub(1e6 * (dd[:, 0] - tr[:, 0]))
    res = cub(1e6 * (dd[:, 0] / kk[use] - tr[:, 0]))
    err = 1e6 * np.hypot(dd[:, 1], tr[:, 1])
    k_hp = kk[use] - median_filter(kk[use], 9, mode='nearest')
    fm = np.median(r['flux'], axis=0)[use]
    five = [
        np.sum(fm[i : i + 5] * res[i : i + 5]) / fm[i : i + 5].sum() for i in range(len(res) - 4)
    ]
    print(
        f'{label}: kappa pattern rms {1e2 * k_hp.std():.2f}%; raw {raw.std():.0f}, with kappa {res.std():.0f}, noise {np.median(err):.0f}; 5 columns {np.std(five):.0f}; white rp^2 {1e6 * orb["rp"] ** 2:.0f}'
    )
    for n in np.unique(reads[use]):
        m = reads[use] == n
        print(
            f'   {int(n)} reads ({m.sum():2d}): raw {raw[m].std():3.0f}, with kappa {res[m].std():3.0f}, noise {np.median(err[m]):.0f}, kappa rms {1e2 * k_hp[m].std():.2f}%'
        )
    out[label] = (res, k_hp, use)
print(
    f"residuals of the two: r {np.corrcoef(out['shared curve'][0], out['per-pixel curves'][0])[0, 1]:+.2f}; kappa patterns r {np.corrcoef(out['shared curve'][1], out['per-pixel curves'][1])[0, 1]:+.2f}"
)
