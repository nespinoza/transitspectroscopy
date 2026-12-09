"""Does the far-row halo follow the fill landscape? Two direction tests, data against a pixel_phys.py fit.

(a) Across rows. For every visit and column the core row c (brightest in group 1) and the profile asymmetry
    A = (F[c+1] - F[c-1])/(F[c+1] + F[c-1]) (F: counts gained in group 1). The curvature of a pixel is the
    mean second difference of its recorded counts over groups 2-6 (group 1 is left out: it carries the
    first-group factor; zero points cancel). The halo asymmetry is (sum C[c+d] - sum C[c-d])/(sum C[c+d] + sum C[c-d])
    for d = 2 and d = 3-4, in bins of A. A kernel that is symmetric about the light already gives some
    trend with A (the far rows on the bright side are closer to the light); the fit has that geometry.
    If the data lean further towards the empty side than the model, the carriers follow the fill gradient.
(b) Along columns. In the core rows, the curvature the fit misses (data - model) against the broad
    second difference of the light along the row, mean(F[j+-2..4]) - F[j] in units of F[j]. The fit has
    nearest-column sharing (k_x) but no far columns; a halo along x would show as a trend.
  python prism_multi/halo_direction.py [phys tag]   (from validation/; default F1)
Output: runs/prism_multi/pixel/halo_direction_<tag>.txt, prism_multi/doc/pixel/halo_direction_<tag>.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HTAG = sys.argv[1] if len(sys.argv) > 1 else 'F1'
OUT = Path('runs/prism_multi/pixel')
zf = np.load(OUT/f'phys_{HTAG.lower()}.npz') if (OUT/f'phys_{HTAG.lower()}.npz').exists() else np.load(OUT/f'phys_{HTAG}.npz')
OPTS = [k for k in ('kxy', 'pwwide', 'famoff', 'logc', 'strip', 'glamp', 'qlin', 'cquad', 'far', 'diff') if k in zf.files and bool(zf[k])]
sys.argv = ['pixel_phys.py', '_halo', '0', 'hop', 'spillw', 'width', 'relax'] + OPTS
src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
P = {'__name__': 'pp'}
exec(compile(src, 'prism_multi/pixel_phys.py', 'exec'), P)
jnp, jax = P['jnp'], P['jax']
NR, NC, NH, idx, IFG = P['NR'], P['NC'], P['NH'], P['idx'], P['IFG']
rows, pcols = P['rows'], P['cols']
x = zf['x']
h, wq, fg = jnp.asarray(x[:NH]), jnp.asarray(x[NH:NH + NR*NC].reshape(NR, NC)), x[IFG[0]:IFG[1]]

# model ramps on the patch: training visits predicted, held-out ones from the saved fits
MOD = {}
for i, k in enumerate(P['TRAIN']):
    lam = jnp.exp(jnp.asarray(x[slice(*idx[k])]).reshape(NR, NC))
    MOD[k] = np.asarray(P['predict'](lam, wq, h, fg[i], P['REC'][k].shape[0])[0])
jax.clear_caches()
MOD['wasp39'] = zf['test_model']
t1 = OUT/f'phys_t1{HTAG.lower()}.npz'
if t1.exists():
    MOD['trappist1new'] = np.load(t1)['test_model']

# data, all columns
z1, z2, z3 = (np.load(OUT/f) for f in ('medians.npz', 'medians_extra.npz', 'medians_new.npz'))
cols = z1['cols']
jp = np.searchsorted(cols, pcols)
DATA = {}
for k in MOD:
    X = (z1 if k in z1.files else z2 if k in z2.files else z3)[k].astype(float).copy()
    for rr, cc in P['C'].HOT:
        if rr in rows and cc in cols:
            a, b = list(rows).index(rr), list(cols).index(cc)
            X[:, a, b] = 0.5*(X[:, a, b - 1] + X[:, a, b + 1])
    DATA[k] = X


def curv(X):
    """Mean second difference over groups 2-6 (DN per group^2), per pixel."""
    Y = X[1:6]
    return np.mean(Y[2:] - 2*Y[1:-1] + Y[:-2], 0) if len(Y) >= 3 else None


# ---------------------------------------------------------------- (a) across rows
recs = []          # visit, column, in patch, A, C at c-4..c+4 (data), same for model (nan outside the patch)
for k, X in DATA.items():
    Cd = curv(X)
    if Cd is None:
        continue
    F = X[1] - X[0]
    Cm = curv(MOD[k])
    for j in range(len(cols)):
        c = int(np.argmax(F[:, j]))
        if F[c, j] < 5e3 or c < 4 or c > NR - 5:
            continue
        A = (F[c + 1, j] - F[c - 1, j])/(F[c + 1, j] + F[c - 1, j])
        m = np.full(9, np.nan)
        inp = cols[j] in pcols
        if inp:
            jj = list(pcols).index(cols[j])
            m = Cm[c - 4:c + 5, jj]
        recs.append((k, j, inp, A, Cd[c - 4:c + 5, j], m))
A = np.array([r[3] for r in recs])
CD = np.stack([r[4] for r in recs])
CM = np.stack([r[5] for r in recs])
INP = np.array([r[2] for r in recs])
VIS = np.array([r[0] for r in recs])
edges = np.quantile(A, np.linspace(0, 1, 7))
rng = np.random.default_rng(1)


def asym(C, sel, d):
    up, dn = (C[sel][:, [4 - e for e in d]].sum(), C[sel][:, [4 + e for e in d]].sum())
    return (dn - up)/(dn + up)


def binned(C, base, d, nb=300):
    out = []
    for b in range(6):
        s = base & (A >= edges[b]) & (A <= edges[b + 1])
        ii = np.flatnonzero(s)
        v = asym(C, s, d)
        bs = [asym(C[ii[rng.integers(0, len(ii), len(ii))]], np.ones(len(ii), bool), d) for _ in range(nb)]
        out.append((np.median(A[s]), v, np.std(bs), len(ii)))
    return np.array(out)


RES = {}
for dname, d in (('2 rows', [2]), ('3-4 rows', [3, 4])):
    RES[dname] = dict(all=binned(CD, np.ones(len(A), bool), d), patch=binned(CD, INP, d), model=binned(CM, INP, d))

lines = [f'(a) halo across rows, phys_{HTAG}: {len(A)} visit-columns with a core above 5 kDN in group 1 '
         f'({INP.sum()} in the model patch, columns {pcols[0]}-{pcols[-1]}); visits: {", ".join(sorted(set(VIS)))}',
         '  profile asymmetry A = (F[c+1]-F[c-1])/(sum); halo asymmetry (C below - C above)/(sum), below = higher row',
         '  index; a positive slope: more far-row curvature on the brighter side']
for dname in RES:
    lines.append(f'  {dname}:   {"A":>7s} {"data, all cols":>18s} {"data, patch":>16s} {"model, patch":>16s}')
    for b in range(6):
        ra, rp, rm = (RES[dname][s][b] for s in ('all', 'patch', 'model'))
        lines.append(f'            {ra[0]:+7.3f} {ra[1]:+9.3f}+-{ra[2]:.3f} {rp[1]:+9.3f}+-{rp[2]:.3f} {rm[1]:+9.3f}+-{rm[2]:.3f}'
                     f'   (patch A {rp[0]:+.3f})')
    for s in ('all', 'patch', 'model'):
        t = RES[dname][s]
        w = 1/t[:, 2]**2
        sl = np.polyfit(t[:, 0], t[:, 1], 1, w=np.sqrt(w))[0]
        lines.append(f'    slope d(halo asymmetry)/dA, {s:6s}: {sl:+.2f}')
# mean curvature per side, patch, data vs model
mu_d, mu_m = np.nanmean(CD[INP], 0), np.nanmean(CM[INP], 0)
lines.append('  mean curvature on the patch (DN/group^2), rows c-4..c+4: data ' + ' '.join(f'{v:+.2f}' for v in mu_d))
lines.append('                                                         model ' + ' '.join(f'{v:+.2f}' for v in mu_m))

# ---------------------------------------------------------------- (b) along columns
R, LB, LN, FF, KV, KR, KJ = [], [], [], [], [], [], []
for k, X in DATA.items():
    Cd = curv(X)
    if Cd is None:
        continue
    Cm = curv(MOD[k])
    F = X[1] - X[0]
    for jj in range(2, NC - 2):                  # skip the patch edges (edge padding of the model)
        j = jp[jj]
        c = int(np.argmax(F[:, j]))
        for dr in (-1, 0, 1):
            r = c + dr
            if F[r, j] < 1.5e3:
                continue
            fb = np.mean(F[r, [j - 4, j - 3, j - 2, j + 2, j + 3, j + 4]])
            R.append(Cd[r, j] - Cm[r, jj])
            LB.append((fb - F[r, j])/F[r, j])
            LN.append((0.5*(F[r, j - 1] + F[r, j + 1]) - F[r, j])/F[r, j])
            FF.append(F[r, j])
            KV.append(k)
            KR.append(r)
            KJ.append(j)
R, LB, LN, FF, KV, KR, KJ = map(np.array, (R, LB, LN, FF, KV, KR, KJ))
bq = np.quantile(LB, np.linspace(0, 1, 9))
BX = []
for b in range(8):
    s = (LB >= bq[b]) & (LB <= bq[b + 1])
    BX.append((np.median(LB[s]), np.mean(R[s]), np.std(R[s])/np.sqrt(s.sum()), s.sum()))
BX = np.array(BX)
Afit = np.c_[np.ones_like(R), LB, LN, FF/1e4]
coef, *_ = np.linalg.lstsq(Afit, R, rcond=None)
res = R - Afit @ coef
cov = np.sum(res**2)/(len(R) - 4)*np.linalg.inv(Afit.T @ Afit)
lines += ['', f'(b) halo along columns: {len(R)} core-row pixels (c-1..c+1, group-1 gain > 1.5 kDN) on the patch',
          '  curvature missed by the fit (data - model, DN/group^2) against the broad second difference of the light',
          '  along the row, L = (mean F[j+-2..4] - F[j])/F[j]; L > 0: the pixel sits in a dip, brighter columns around it',
          f'  {"L":>8s} {"miss":>8s} {"err":>6s} {"pixels":>6s}']
for b in BX:
    lines.append(f'  {b[0]:+8.3f} {b[1]:+8.2f} {b[2]:6.2f} {int(b[3]):6d}')
names = ('const', 'broad L', 'nearest L', 'F/10k')
lines.append('  regression miss = a + b L_broad + c L_nearest + d F/10k: '
             + ', '.join(f'{n} {v:+.2f}+-{np.sqrt(cov[i, i]):.2f}' for i, (n, v) in enumerate(zip(names, coef))))

# (b2) does the trend follow each visit's own spectrum, or detector pixels?
lines += ['', '(b2) own spectrum or detector pixel? slope of the miss on L (DN/group^2 per unit L)',
          f'  {"visit":14s} {"pixels":>6s} {"own L":>14s} {"L of the other visits":>22s} {"r(L own, L other)":>18s}']
LO = np.full(len(R), np.nan)          # mean L of the other visits at the same detector pixel
DO = np.full(len(R), np.nan)          # mean miss of the other visits at the same detector pixel
for i in range(len(R)):
    s_ = (KR == KR[i]) & (KJ == KJ[i]) & (KV != KV[i])
    if s_.any():
        LO[i], DO[i] = LB[s_].mean(), R[s_].mean()


def slope(xv, yv):
    A_ = np.c_[np.ones_like(xv), xv]
    c_, *_ = np.linalg.lstsq(A_, yv, rcond=None)
    rr = yv - A_ @ c_
    cv = np.sum(rr**2)/max(len(yv) - 2, 1)*np.linalg.inv(A_.T @ A_)
    return c_[1], np.sqrt(cv[1, 1])


for k in sorted(set(KV)):
    s_ = (KV == k)
    so = s_ & np.isfinite(LO)
    b1, e1 = slope(LB[s_], R[s_])
    b2, e2 = slope(LO[so], R[so]) if so.sum() > 5 else (np.nan, np.nan)
    rc = np.corrcoef(LB[so], LO[so])[0, 1] if so.sum() > 5 else np.nan
    lines.append(f'  {k:14s} {s_.sum():6d} {b1:+8.0f}+-{e1:<5.0f} {b2:+14.0f}+-{e2:<5.0f} {rc:+18.2f}')
ok = np.isfinite(LO)
Aj = np.c_[np.ones(ok.sum()), LB[ok], LO[ok], DO[ok]]
cj, *_ = np.linalg.lstsq(Aj, R[ok], rcond=None)
rj = R[ok] - Aj @ cj
cvj = np.sum(rj**2)/(ok.sum() - 4)*np.linalg.inv(Aj.T @ Aj)
lines.append('  all, joint: miss = a + b L_own + c L_other + d (miss of the other visits at the pixel): '
             + ', '.join(f'{n} {v:+.2f}+-{np.sqrt(cvj[i, i]):.2f}' for i, (n, v) in
                         enumerate(zip(('const', 'L own', 'L other', 'miss other'), cj))))
lines.append(f'  correlation of the miss with the other visits at the same pixel: r = {np.corrcoef(R[ok], DO[ok])[0, 1]:+.2f}; '
             f'of L own with L other: r = {np.corrcoef(LB[ok], LO[ok])[0, 1]:+.2f}')

# (b3) clean split: the dip pattern of visits whose spectra differ (M dwarfs against G/K stars)
MDW = {'trappist1a', 'trappist1b', 'trappist1c', 'trappist1d', 'trappist1new', 'lp791', 'toi3714', 'toi3984'}
CLS = np.array([k in MDW for k in KV])
LX = np.full(len(R), np.nan)          # mean L of the other spectral class at the same detector pixel
for i in range(len(R)):
    s_ = (KR == KR[i]) & (KJ == KJ[i]) & (CLS != CLS[i])
    if s_.any():
        LX[i] = LB[s_].mean()
CUR = {}
for k in set(KV):
    X = DATA[k]
    F = X[1] - X[0]
    cc = curv(X)
    CUR[k] = np.median([abs(cc[int(np.argmax(F[:, j])), j]) for j in jp])/1e3
W_ = np.array([CUR[k] for k in KV])
lines += ['', '(b3) own dips against the dips of the other spectral class (M dwarfs vs G/K) at the same pixel',
          f'  {"visit":14s} {"class":>5s} {"core curv":>9s} {"r(own, other cl.)":>17s} {"own L":>14s} {"other-class L":>14s}  (joint fit)']
for k in sorted(set(KV)):
    s_ = (KV == k) & np.isfinite(LX)
    if s_.sum() < 10:
        continue
    A_ = np.c_[np.ones(s_.sum()), LB[s_], LX[s_]]
    c_, *_ = np.linalg.lstsq(A_, R[s_], rcond=None)
    rr = R[s_] - A_ @ c_
    cv = np.sum(rr**2)/(s_.sum() - 3)*np.linalg.inv(A_.T @ A_)
    lines.append(f'  {k:14s} {"M" if k in MDW else "G/K":>5s} {CUR[k]:9.2f} {np.corrcoef(LB[s_], LX[s_])[0, 1]:+17.2f} '
                 f'{c_[1]:+8.0f}+-{np.sqrt(cv[1, 1]):<5.0f} {c_[2]:+8.0f}+-{np.sqrt(cv[2, 2]):<5.0f}')
ok = np.isfinite(LX)
for lab, sel in (('all', ok), ('M dwarfs', ok & CLS), ('G/K', ok & ~CLS)):
    A_ = np.c_[np.ones(sel.sum()), W_[sel]*LB[sel], W_[sel]*LX[sel]]
    c_, *_ = np.linalg.lstsq(A_, R[sel], rcond=None)
    rr = R[sel] - A_ @ c_
    cv = np.sum(rr**2)/(sel.sum() - 3)*np.linalg.inv(A_.T @ A_)
    lines.append(f'  pooled, {lab:9s} ({sel.sum()} pixels; L scaled by the visit core curvature in kDN/group^2): '
                 f'own {c_[1]:+.0f}+-{np.sqrt(cv[1, 1]):.0f}, other class {c_[2]:+.0f}+-{np.sqrt(cv[2, 2]):.0f}; '
                 f'r(own, other) {np.corrcoef(LB[sel], LX[sel])[0, 1]:+.2f}')
np.savez(OUT/f'halo_direction_{HTAG}.npz', visit=KV, row=rows[KR], col=cols[KJ], miss=R, L=LB, L_other_class=LX,
         core_curv=W_, light=FF)
txt = '\n'.join(lines)
print(txt)
(OUT/f'halo_direction_{HTAG}.txt').write_text(txt + '\n')

# ---------------------------------------------------------------- plot
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for a, dname in zip(ax[:2], RES):
    for s, col, lab, off in (('all', 'k', 'data, all columns', -0.002), ('patch', 'C0', 'data, model patch', 0.),
                             ('model', 'C3', f'model phys_{HTAG}, patch', 0.002)):
        t = RES[dname][s]
        a.errorbar(t[:, 0] + off, t[:, 1], t[:, 2], fmt='o-', color=col, label=lab, ms=4, capsize=2)
    a.axhline(0, color='0.6', lw=0.8)
    a.axvline(0, color='0.6', lw=0.8)
    a.set_xlabel('profile asymmetry A = (F[c+1] - F[c-1]) / sum')
    a.set_ylabel('far-row curvature asymmetry (below - above) / sum')
    a.set_title(f'(a) {dname} from the core', loc='left', fontsize=10)
ax[0].legend(fontsize=8)
a = ax[2]
a.errorbar(BX[:, 0], BX[:, 1], BX[:, 2], fmt='o-', color='k', ms=4, capsize=2)
a.axhline(0, color='0.6', lw=0.8)
a.set_xlabel('broad dip along the row: (mean F[j±2..4] - F[j]) / F[j]')
a.set_ylabel(f'curvature missed, data - phys_{HTAG} (DN/group²)')
a.set_title('(b) core rows: halo along columns?', loc='left', fontsize=10)
fig.tight_layout()
o = Path(f'prism_multi/doc/pixel/halo_direction_{HTAG}.png')
fig.savefig(o, dpi=110)
print('saved', o)
