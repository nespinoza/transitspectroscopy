"""E8: does the pixel-level lamp law beat the column sum? A matched filter over pixels and reads,
with the response from the law, on full WASP-39 b light curves: reads where no pixel within +-2
rows, +-1 column is above 53 kDN. Compared with the column sum, against SOSS at the PRISM
resolution. Run from validation/.
"""

import sys, json

import numpy as np

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import prism_colsum_lc as C
import soss_fine as S

B = 'runs/prism_multi/brainstorm/'
SC = 6e4
RANGES = ((0.6, 2.06), (0.86, 2.06), (1.0, 1.7))
fine = np.load(S.OUT)['fine']
e = np.load(C.LAMP_CURVE)
gu = np.linspace(0, 1.4, 6001)
lu = gu + sum(c * gu ** (n + 2) for n, c in enumerate(e))
g = lambda s: np.interp(s / SC, lu, gu) * SC
L = lambda x: (
    (np.asarray(x) / SC + sum(c * (np.asarray(x) / SC) ** (n + 2) for n, c in enumerate(e))) * SC
)
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
use = first >= 1000
ramps, times = ramps[use], times[use]
for r, c in C.HOT:
    if r in rows and c in cols:
        i, j = list(rows).index(r), list(cols).index(c)
        ramps[:, :, i, j] = 0.5 * (ramps[:, :, i, j - 1] + ramps[:, :, i, j + 1])
med = np.median(ramps, axis=0)
K = med.shape[0]
t = np.arange(1, K + 1.0)[:, None, None] - 0.005
rsel = (rows >= 10) & (rows <= 20)
wl = C.wavelengths(cols)


def forward(lam, a):
    Q = lam[None] * t
    Q2 = Q**2
    S_ = Q - a / 4 * (2 * Q2 - np.roll(Q2, 1, 1) - np.roll(Q2, -1, 1))
    return g(S_)


def light(a):
    lam = L(np.maximum(med[0], 0.0)) / t[0]
    for _ in range(8):
        lam = lam * np.where(
            forward(lam, a)[0] > 30, med[0] / np.maximum(forward(lam, a)[0], 1.0), 1.0
        )
    return lam


plateau = med > 53e3
near = np.zeros_like(plateau)
for dy in range(-2, 3):
    for dx in (-1, 0, 1):
        near |= np.roll(np.roll(plateau, dy, 1), dx, 2)
near = np.logical_or.accumulate(near, axis=0)
usable = ~near
usable[:, ~rsel] = False
zero = np.zeros((1,) + med.shape[1:])
dX = np.diff(np.r_[zero, med], axis=0)
var = 2 * 7.1**2 + np.maximum(dX, 10.0) / 1.4
var[0] = 28.0**2 + 7.1**2 + np.maximum(dX[0], 10.0) / 1.4


def stats(edges, d, err, truth, label):
    w_ = 0.5 * (edges[:-1] + edges[1:])
    out = []
    for lo, hi in RANGES:
        m = (w_ > lo) & (w_ < hi) & np.isfinite(d) & np.isfinite(truth[:, 0])
        r = 1e6 * (d[m] - truth[m, 0])
        c = r - np.polyval(np.polyfit(w_[m], r, 3), w_[m])
        er = 1e6 * np.hypot(err[m], truth[m, 1])
        out.append(
            f'{lo}-{hi}: mean {r.mean():5.0f} rms {r.std():4.0f} cubic {c.std():4.0f} err '
            f'{1e6 * np.median(err[m]):3.0f} chi2 {np.sum(c**2 / er**2):4.0f}/{m.sum() - 4}'
        )
    print(f'{label:40s} ' + ' | '.join(out), flush=True)


ref = np.load(B + 'e1m_lt53.npz')
orb = json.loads(str(ref['orbit']))
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
edges = ref['edges']
truth = S.truth_for_bins(edges, wl, np.median(ref['flux'], axis=0), 2.0, fine)
stats(edges, ref['depth'], ref['error'], truth, 'column sum, raw')
stats(edges, ref['depth'] / ref['kappa'], ref['error'] / ref['kappa'], truth, 'column sum, /kappa')
dR = np.diff(
    np.concatenate([np.zeros((len(ramps), 1) + med.shape[1:], np.float32), ramps], 1), axis=1
)
for a in (2.1e-6, 1.15e-6, 0.0):
    lam = light(a)
    J = (forward(lam, a) - forward(lam * (1 - 0.0225), a)) / 0.0225
    dJ = np.diff(np.r_[zero, J], axis=0)
    w = usable * dJ / var
    den = (w * dJ).sum((0, 1))
    num = (dR * w[None]).sum((1, 2))
    depth, error = [], []
    for lo, hi, c in zip(edges[:-1], edges[1:], 0.5 * (edges[:-1] + edges[1:])):
        m = (wl >= lo) & (wl < hi) & (den > 0)
        if not m.any() or hi > 2.84:
            depth.append(np.nan), error.append(np.nan)
            continue
        f = 1 + (num[:, m].sum(1) - np.median(num[:, m].sum(1))) / den[m].sum()
        q1, q2 = (np.interp(c, wide['centres'][ok], wide[n][ok]) for n in ('q1', 'q2'))
        d_, e_, _ = C.fit_bin(f, times, orb, C.ORBITS['wasp39']['per'], q1, q2, 1)
        depth.append(d_), error.append(e_)
    stats(edges, np.array(depth), np.array(error), truth, f'pixel filter, a = {a * 1e6:.2f}e-6')
    # the same with jitter projected out: first mode of the pixel-level residuals, per band
