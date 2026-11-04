"""Model-free differential depth per pixel: y_k = X_out,k - X_in,k = delta t_k X'(t_k) at each
read whose local slope is well defined (ENO choice of one-sided or central stencil); a kink between
two usable reads is harmless. No detector model. Compared with the group cut and SOSS."""

import os, sys, json

os.environ['PRISM_DATASETS'] = 'base'
sys.path.insert(0, 'prism_multi')
import numpy as np
import prism_share_model as M

THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
FULL_M = 3000.0
P = M.prepare('runs/prism_multi')  # window rows 9-21 + ring, columns 40-205 + ring
so, si = P['states']['wasp39'], P['states']['wasp39_in']
Xo, Xi = so['x'], si['x']  # medians over OOT (pre + post) and flat bottom
K, nr, nc = Xo.shape
full = P['full']
t = np.arange(1, K + 1.0)
X0 = np.concatenate([np.zeros((1, nr, nc)), Xo])  # X0[k + 1] = read k, X0[0] = reset
Dk = np.diff(X0, axis=0)  # Dk[k]: increment ending at read k


def slopes():
    """slope at each read and a usable flag."""
    S = np.full(Xo.shape, np.nan)
    use = np.zeros(Xo.shape, bool)
    for k in range(K):
        cand = []
        # left: D[k-1], D[k] (reads k-2, k-1, k), k >= 1
        if k >= 1:
            cand.append((np.abs(Dk[k] - Dk[k - 1]), 1.5 * Dk[k] - 0.5 * Dk[k - 1]))
        # central: D[k], D[k+1]
        if k + 1 < K:
            cand.append((np.abs(Dk[k + 1] - Dk[k]), 0.5 * (Dk[k] + Dk[k + 1])))
        # right: D[k+1], D[k+2]
        if k + 2 < K:
            cand.append((np.abs(Dk[k + 2] - Dk[k + 1]), 1.5 * Dk[k + 1] - 0.5 * Dk[k + 2]))
        curv = np.stack([c[0] for c in cand])
        sl = np.stack([c[1] for c in cand])
        best = curv.argmin(0)
        S[k] = np.take_along_axis(sl, best[None], 0)[0]
        cmin = np.take_along_axis(curv, best[None], 0)[0]
        ref = np.maximum(np.abs(S[k]), 20.0)
        use[k] = cmin / ref < THR
        # left and right both smooth but disagreeing: kink at the read, ambiguous
        if k >= 1 and k + 2 < K:
            l, r = cand[0][1], cand[-1][1]
            lc, rc = cand[0][0], cand[-1][0]
            amb = (lc / ref < THR) & (rc / ref < THR) & (np.abs(l - r) / ref > 2 * THR)
            use[k] &= ~amb
    plateau = Xo >= full[None] - FULL_M
    return S, use & ~plateau


S, use = slopes()
G = t[:, None, None] * S
y = Xo - Xi
# pixelwise increments between consecutive usable reads
rows = slice(10 - P['r0'], 21 - P['r0'])
keep = ~np.any([s['mask'] for s in P['states'].values()], axis=0)
for r, c in ((14, 125), (21, 130), (9, 257)):
    if 0 <= r - P['r0'] < nr and 0 <= c - P['c0'] < nc:
        keep[r - P['r0'], c - P['c0']] = False
num = np.zeros(nc)
den = np.zeros(nc)
frac_used = np.zeros(nc)
tot = np.zeros(nc)
num_groups = np.zeros((K, nc))
den_groups = np.zeros((K, nc))
for i in range(nr):
    if not (10 - P['r0'] <= i < 21 - P['r0']):
        continue
    for j in range(nc):
        if not keep[i, j]:
            continue
        a, ya, Ga, Xa = -1, 0.0, 0.0, 0.0
        for k in range(K):
            if not use[k, i, j]:
                continue
            dy, dG, dX = y[k, i, j] - ya, G[k, i, j] - Ga, Xo[k, i, j] - Xa
            var = 2 * 7.1**2 + max(dX, 10.0) / 1.4
            num[j] += dy * dG / var
            den[j] += dG**2 / var
            ya, Ga, Xa, a = y[k, i, j], G[k, i, j], Xo[k, i, j], k
        tot[j] += Xo[-1, i, j]
        frac_used[j] += Xa
delta = num / np.maximum(den, 1e-30)
# per bin
soss = {o: np.load(M.RUNS / f'soss/spectrum_self_ld_order{o}.npz') for o in (1, 2)}
sd = {round(e, 2): d for o in (2, 1) for e, d in zip(soss[o]['edges'][:-1], soss[o]['depth'])}
li, lo = P['lam_cut']['wasp39_in'], P['lam_cut']['wasp39_out']
rows_b = np.arange(nr)[rows]
tab = []
for b, e in enumerate(P['edges']):
    m = P['column_bin'] == b
    m[0] = m[-1] = False
    if not m.any() or round(float(e), 2) not in sd:
        continue
    d = num[m].sum() / den[m].sum()
    cut = 1 - li[rows][:, m].sum() / lo[rows][:, m].sum()
    err = 1 / np.sqrt(den[m].sum() / (np.pi / 2 * (1 / si['blocks'] + 1 / so['blocks']) / 20))
    tab.append(
        (
            float(e),
            d * 1e6,
            cut * 1e6,
            sd[round(float(e), 2)] * 1e6,
            err * 1e6,
            int(m.sum()),
            Xo[-1][rows][:, m].max(),
        )
    )
tab = np.array(tab)
wl = tab[:, 0] + 0.02
print('THR', THR)
print(' bin  stretch   cut    soss   err  ncol  peak')
for r in tab:
    print(f'{r[0]:.2f} {r[1]:7.0f} {r[2]:7.0f} {r[3]:7.0f} {r[4]:5.0f} {int(r[5]):3d} {r[6]:7.0f}')
for name, c in (('stretch', 1), ('cut', 2)):
    for lo_w, hi_w in ((0.6, 2.08), (0.8, 1.8), (1.0, 1.5)):
        s = (wl > lo_w) & (wl < hi_w)
        res = tab[s, c] - tab[s, 3]
        p = np.polyfit(wl[s], res, 3)
        print(
            f'{name} - SOSS {lo_w}-{hi_w} um: {s.sum()} bins, mean {res.mean():.0f}, rms '
                f'{res.std():.0f}, '
            f'rms about cubic {(res - np.polyval(p, wl[s])).std():.0f}; median err '
                f'{np.median(tab[s, 4]):.0f}'
        )
np.savez(
    'runs/prism_multi/brainstorm/stretch_pixel.npz',
    tab=tab,
    delta=delta,
    cols=np.arange(nc) + P['c0'],
    use=use,
    G=G,
    y=y,
    Xo=Xo,
    Xi=Xi,
    full=full,
    r0=P['r0'],
    c0=P['c0'],
)
