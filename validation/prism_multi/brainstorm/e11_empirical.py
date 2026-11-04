"""E11: is the column sum's response after a fill a universal function of how far past the fill the
read is? For each column of WASP-39 b: depth d from reads before the first fill; then at later
reads, the measured local slope C'(t_k) = y_k/(d t_k) relative to the column's rate, against
t_k/t_f, with t_f the first fill time. Fitted on even columns, predicted on odd ones. Truth-
free. Also horizontal spill at the ends of filled stretches in the slow ramps. Run from
validation/.
"""

import sys, glob

import numpy as np

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

B = 'runs/prism_multi/brainstorm/'
L = C.own_curve('lamp')
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
keep = first >= 1000
ramps, first = ramps[keep], first[keep]
for r, c in C.HOT:
    if r in rows and c in cols:
        i, j = list(rows).index(r), list(cols).index(c)
        ramps[:, :, i, j] = 0.5 * (ramps[:, :, i, j - 1] + ramps[:, :, i, j + 1])


def med(a, b):
    k = (first >= a) & (first + block <= b)
    return np.median(ramps[k], axis=0), np.mean(first[k] + block / 2)


pre, tp = med(1000, 8200)
post, tq = med(15900, 21500)
parts = [med(a, a + 1500) for a in (11240, 12740)]
inn, ti = med(11240, 14240)


def base_at(tc):
    f = (tc - tp) / (tq - tp)
    return pre * (1 - f) + post * f


rsel = np.abs(rows - 15) <= 5
xo = base_at(ti)
K = xo.shape[0]
t = np.arange(1, K + 1.0) - 0.005
Co = L(xo)[:, rsel].sum(1)
y = Co - L(inn)[:, rsel].sum(1)
ys = [(L(base_at(tc))[:, rsel].sum(1) - L(x)[:, rsel].sum(1)) for x, tc in parts]
peak = xo[:, rsel].max(1)
good = np.nonzero((cols >= 60) & (cols < 150))[0]
rate = np.diff(np.r_[np.zeros((1, Co.shape[1])), Co], axis=0)
rows_tab = []
for j in good:
    usable = np.nonzero(peak[:, j] < 50e3)[0]
    if not len(usable) or usable[-1] == K - 1:
        continue
    n = usable[-1]
    lam = np.mean(Co[usable, j] / t[usable])
    d = np.sum(y[usable, j] * t[usable]) / np.sum(lam * t[usable] ** 2)
    # first fill time: the top pixel's own trend extrapolated to 55.4 kDN
    px = xo[:, rsel, j]
    top = np.argmax(px[n])
    q = L(px[:, top])
    qf = L(np.array(55.4e3))
    tf = t[n] + (qf - q[n]) / max(q[n] - (q[n - 1] if n else 0.0), 1.0)
    for k in range(n + 1, K):
        rows_tab.append(
            (
                j,
                k,
                t[k] / tf,
                y[k, j] / (d * t[k] * lam),
                ys[0][k, j] / (d * t[k] * lam),
                ys[1][k, j] / (d * t[k] * lam),
            )
        )
T = np.array(rows_tab)
print(f'{len(T)} column-reads after the fill; slope relative to the column rate against t/t_f')
bins = np.array([0.8, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.5])
even = T[:, 0] % 2 == 0
curve = [
    np.median(T[even & (T[:, 2] >= a) & (T[:, 2] < b), 3])
    if (even & (T[:, 2] >= a) & (T[:, 2] < b)).sum()
    else np.nan
    for a, b in zip(bins[:-1], bins[1:])
]
mid = 0.5 * (bins[:-1] + bins[1:])
ok = np.isfinite(curve)
pred = np.interp(T[:, 2], mid[ok], np.array(curve)[ok])
odd = ~even
res = T[odd, 3] - pred[odd]
split_noise = 0.5 * (T[odd, 4] - T[odd, 5])
print('  t/t_f: ' + ' '.join(f'{m:5.2f}' for m in mid))
print('  slope: ' + ' '.join(f'{v:5.3f}' for v in curve))
print(
    f'  odd columns, predicted from the even ones: rms {res.std():.3f}, 1.4826 MAD '
        f'{1.4826 * np.median(np.abs(res - np.median(res))):.3f}; noise from halves '
            f'{1.4826 * np.median(np.abs(split_noise)):.3f}'
)
need = 0.01
print(f'  needed for use in the depths: about {need}')

# horizontal spill: pixel whose neighbour in the row never fills; slow ramps
print(
    'Horizontal spill at the ends of filled stretches: gain of the neighbour in the row and '
        'of rows +-1,'
)
print('percent of the filled pixel light')
Ls = C.own_curve('lamp')
out = []
for f in sorted(glob.glob(B + 'slow/pg1057_*.npz')) + sorted(glob.glob(B + 'slow/tyc4433_*.npz')):
    m = np.load(f)['m'].astype(float)
    Kk, nr, nc = m.shape
    r0 = (m[3] - m[0]) / 3
    X = m - m[0] + r0
    q = Ls(X)
    last = np.median(np.diff(m[-6:], axis=0), axis=0)
    filled = (X[-1] > 50e3) & (last < 0.05 * r0) & (r0 > 50)
    filled[14, 125 - 16] = False
    kf = np.where(filled, np.argmax(X >= X[-1][None] - 300.0, axis=0), Kk + 99)
    tt = np.arange(Kk)
    for i, j in np.argwhere(filled):
        if not (3 <= i < nr - 3 and 3 <= j < nc - 3):
            continue
        k = kf[i, j]
        nw = min(k - 2, 40)
        after = min(Kk - 1 - k - 2, 30)
        if nw < 2 or after < 4:
            continue
        lam = (q[k - 2, i, j] - q[0, i, j]) / (k - 2)
        for dx in (-1, 1):
            if kf[i, j + dx] < Kk:  # the row neighbour fills too
                continue
            if X[-1, i, j + dx] > 45e3:  # own knee would confuse the rate
                continue
            g = {}
            for name, (a, b) in dict(h=(0, dx), up=(-1, 0), dn=(1, 0), far=(0, 2 * dx)).items():
                y_ = q[k - 2 - nw : k - 2, i + a, j + b]
                p = np.polyfit(tt[k - 2 - nw : k - 2], y_, 1)[0]
                g[name] = (
                    (q[k + 2 + after, i + a, j + b] - q[k + 2, i + a, j + b]) / after - p
                ) / lam
            out.append(
                (
                    g['h'],
                    g['up'],
                    g['dn'],
                    g['far'],
                    r0[i, j + dx] / lam,
                    f.split('/')[-1].startswith('pg'),
                )
            )
out = np.array(out)
if len(out):
    for nm, mm in (('PG 1057', out[:, 5] > 0), ('TYC 4433', out[:, 5] == 0)):
        if mm.sum():
            q_ = 100 * np.median(out[mm], axis=0)
            print(
                f'  {nm}: n {mm.sum()}: row neighbour {q_[0]:5.1f}%, two along {q_[3]:5.1f}%, '
                    f'rows -1 {q_[1]:5.1f}%, +1 {q_[2]:5.1f}%; neighbour light '
                        f'{q_[4] / 100:.2f} of the filled'
            )
