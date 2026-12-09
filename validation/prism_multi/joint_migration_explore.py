"""Exploratory: one response curve and one charge-migration law for every pixel of every target, without box sums.

Physics. A pixel's linearised level is Q(X) = X (1 + sum_n c_n u^(n+1)), u = X/6e4, the same curve for all pixels
(G). On top, during each group charge flows between neighbouring pixels: the pixel with more stored charge repels
the arriving charge towards its neighbour (brighter-fatter), so the flow from p to q in group k is
    f_pq,k = sum_m a_d,m [g_m(Xp) - g_m(Xq)] (Fp + Fq)/2,   g_m(X) = (X/6e4)^m, m = 1, 2,
at the mid-group levels, for neighbour offsets d = (1 row), (2 rows), (1 column), (diagonal). The sender loses f;
the receiver gains eta_d f. eta = 1 conserves charge (what box sums assume); eta < 1 loses it. Parametrised as
sender coefficients a_d,m and receiver coefficients b_d,m = eta_d a_d,m, both free, so the fit decides.
Model per pixel and group difference:  dQ_p,k = F_p - sum_q [max(f_pq,0) a-part] + [receiver part]; F_p (the light) is profiled out
(demeaned over the pixel's valid group differences). Linear in (c, a, b). No box sums enter the fit: box conservation is checked
afterwards (the curve from the pixels against the curve from 3-column full-height boxes).
Noise: generalised least squares with the group-difference covariance (Poisson + read noise, -s^2 between
neighbouring differences); env JM_WEIGHT_N=1 also weights exposures by their number of integrations.
Data: median ramps per visit (frame_onset.py loader), rows 4-27; fitted pixels rows 6-25 (neighbours within 4-27).
A group difference is used while the pixel's +-2 row, +-1 column neighbourhood is below LFILL at its end.
Fits: C0 curve only; M1 migration with eta = 1; M2 eta free; H hold-out (fit without TRAPPIST-1 and WASP-39,
residuals on them).
  python prism_multi/joint_migration_explore.py   (from validation/)
Output: runs/prism_multi/diff/joint_migration_explore.txt, .npz
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

OUT = Path('runs/prism_multi/diff')
SC, NC, LFILL = 6e4, 3, 38e3
RW = np.arange(4, 28)
FIT_ROWS = np.arange(2, 22)                                            # rows 6-25 in the 4-27 array
HOT = np.array([124, 125, 126, 129, 130, 131, 256, 257, 258])
GRID = np.array([1, 2, 5, 10, 20, 30])*1e3
SKIP_S = 80.0
OFFS = {'1 row': [(1, 0), (-1, 0)], '2 rows': [(2, 0), (-2, 0)], '1 col': [(0, 1), (0, -1)],
        'diag': [(1, 1), (1, -1), (-1, 1), (-1, -1)]}
M = 2
HELD = ('trappist1', 'wasp39')
GAIN, RN = 1.0, 7.0                                                   # e/DN, DN per read (gdiff_noise.py)
import os
WEIGHT_N = os.environ.get('JM_WEIGHT_N', '0') == '1'                  # weight exposures by their integrations
NEFF = 1.0
REACH = int(os.environ.get('JM_REACH', '2'))                        # rows checked for a fill (env)
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def Qrel(c, x):
    return sum(cn*(x/SC)**(n + 1) for n, cn in enumerate(c))


def visit_files():
    vs = {}
    for f in sorted(glob.glob('runs/prism_multi/full/full_*-seg*.npz')
                    + glob.glob('runs/prism_multi/frame/frame_*-seg*.npz')):
        if f.endswith('.part.npz'):
            continue
        name = re.sub(r'-seg\d+\.npz$', '', Path(f).name)
        v = re.sub(r'_\d{5}_\d{5}$', '', name.split('_', 1)[1])
        if Path(f).name.startswith('frame_') and v == 'ph2':
            v = v + '_' + name.split('_')[-2]
        vs.setdefault(v, []).append(f)
    return vs


def median_ramp(files):
    meds, nbs = [], []
    for i, f in enumerate(files):
        z = np.load(f)
        h = json.loads(str(z['header']))
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, RW]
        if i == 0:
            tint = float(h['TGROUP'])*(int(h['NGROUPS']) + 1)
            R = R[int(np.ceil(SKIP_S/(tint*int(z['block'])))):]
        meds.append(np.median(R, axis=0))
        nbs.append(len(R))
    return np.average(meds, axis=0, weights=nbs), sum(nbs)*int(z['block'])


def bad_fix(X):
    g = X[1] - X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    Xn = np.median(np.stack([np.roll(X, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
    return np.where(bad[None], Xn, X)


def shift(a, dr, dc):
    """a[..., r + dr, c + dc] at [..., r, c] (wraps; edges are excluded by the pixel selection)."""
    return np.roll(np.roll(a, -dr, -2), -dc, -1)


def design(X, lo, hi):
    """Per visit: y (dX demeaned), columns (curve terms, migration a and b terms), weights, classes."""
    ng = X.shape[0]
    dX = np.diff(X, axis=0)                                            # (ng-1, nr, nc)
    T = np.stack([X*(X/SC)**(n + 1) for n in range(NC)])
    dT = np.diff(T, axis=1)                                            # (NC, ng-1, nr, nc)
    Xm = 0.5*(X[1:] + X[:-1])
    nbmax = X.copy()
    for dr in range(-REACH, REACH + 1):
        for dc in (-1, 0, 1):
            nbmax = np.maximum(nbmax, shift(X, dr, dc))
    ok = np.cumprod(nbmax[1:] < LFILL, axis=0).astype(bool)           # (ng-1, nr, nc)
    sel = np.zeros(X.shape[1:], bool)
    sel[FIT_ROWS[0]:FIT_ROWS[-1] + 1, max(lo, 1):min(hi, 510) + 1] = True
    for a in (-1, 0, 1):
        sel[:, np.clip(HOT + a, 0, 511)] = False
    okc = ok.copy()
    Fobs = (dX*okc).sum(0)/np.maximum(okc.sum(0), 1)
    sel &= (Fobs > 20) & (ok.sum(0) >= 2)
    ok &= sel[None]
    Z = []
    for name, offs in OFFS.items():
        for m in range(1, M + 1):
            gm = (Xm/SC)**m
            za = np.zeros_like(Xm)
            zb = np.zeros_like(Xm)
            for dr, dc in offs:
                D = gm - shift(gm, dr, dc)
                Fb = 0.5*(Fobs + shift(Fobs, dr, dc))[None]
                f = D*Fb
                za -= np.maximum(f, 0)                                 # sender loses a f
                zb -= np.minimum(f, 0)                                 # receiver gains b |f|
            Z += [za, zb]
    Z = np.stack(Z)                                                    # (2 x noffs x M, ng-1, nr, nc)
    nk = ok.sum(0)

    def dm(a):
        return np.where(ok, a - (a*ok).sum(-3, keepdims=True)/np.maximum(nk, 1), 0)
    # generalised least squares per pixel: group differences D_k have V = F/g + 2 s^2 and Cov[D_k, D_k+1] = -s^2
    # (gdiff_noise.py: g ~ 1 e/DN, s ~ 7 DN); the pixel's light F_p is profiled out under that covariance
    # (whiten with the Cholesky factor, then project out the whitened vector of ones).
    raw = np.stack([dX] + [-dT[n] for n in range(NC)] + list(Z), -1)   # (ng-1, nr, nc, 1+P)
    yw, Aw = [], []
    for n in np.unique(nk[sel]):
        m = sel & (nk == n)
        V = np.moveaxis(raw[:n][:, m], 0, 1)                           # (npix, n, 1+P)
        lam = np.maximum(Fobs[m], 0)/GAIN
        S = np.zeros((m.sum(), n, n))
        i = np.arange(n)
        S[:, i, i] = lam[:, None] + 2*RN**2
        S[:, i[:-1], i[1:]] = S[:, i[1:], i[:-1]] = -RN**2
        L = np.linalg.cholesky(S)
        U = np.linalg.solve(L, V)                                      # whitened
        o = np.linalg.solve(L, np.ones((m.sum(), n, 1)))
        U = U - o*((o*U).sum(1, keepdims=True)/(o*o).sum(1, keepdims=True))
        yw.append(U[..., 0].ravel())
        Aw.append(U[..., 1:].reshape(-1, U.shape[-1] - 1))
    yd = dm(dX)
    Ad = np.stack([-dm(dT[n]) for n in range(NC)] + [dm(z) for z in Z], -1)
    g1 = X[1] - X[0]
    pk = np.argmax(g1, axis=0)
    dist = np.abs(np.arange(X.shape[1])[:, None] - pk[None])
    return dict(y=np.concatenate(yw)*np.sqrt(NEFF), A=np.concatenate(Aw)*np.sqrt(NEFF),
                yd=yd[ok], Ad=Ad[ok],
                dist=np.broadcast_to(dist, ok.shape)[ok], lev=Xm[ok], F=np.broadcast_to(Fobs, ok.shape)[ok],
                k=np.broadcast_to(np.arange(ng - 1)[:, None, None], ok.shape)[ok])


NAMES = [f'{s} {n} m{m}' for n in OFFS for m in range(1, M + 1) for s in ('a', 'b')]
IDX_A = [NC + i for i in range(0, 2*len(OFFS)*M, 2)]
IDX_B = [NC + i for i in range(1, 2*len(OFFS)*M, 2)]


def fit(Ds, mode):
    """mode: 'C0' curve only, 'M1' eta = 1 (b = a), 'M2' eta free."""
    P = NC + 2*len(OFFS)*M
    if mode == 'C0':
        L = np.zeros((P, NC)); L[:NC, :NC] = np.eye(NC)
    elif mode == 'M1':
        L = np.zeros((P, NC + len(IDX_A))); L[:NC, :NC] = np.eye(NC)
        for j, (ia, ib) in enumerate(zip(IDX_A, IDX_B)):
            L[ia, NC + j] = L[ib, NC + j] = 1
    else:
        L = np.eye(P)
    AtA = sum((d['A'] @ L).T @ (d['A'] @ L) for d in Ds)
    Atb = sum((d['A'] @ L).T @ d['y'] for d in Ds)
    q = np.linalg.solve(AtA, Atb)
    chi = sum(((d['y'] - d['A'] @ L @ q)**2).sum() for d in Ds)
    n = sum(len(d['y']) for d in Ds)
    cov = L @ np.linalg.inv(AtA) @ L.T*chi/(n - len(q))
    return L @ q, cov, chi, n


def curve_err(p, cov):
    J = np.array([[(x/SC)**(n + 1) for n in range(NC)] for x in GRID])
    return np.sqrt(np.einsum('ij,jk,ik->i', J, cov[:NC, :NC], J))


def fmtc(c, e=None):
    if e is None:
        return ' '.join(f'{Qrel(c, x)*100:+6.2f}' for x in GRID)
    return ' '.join(f'{Qrel(c, x)*100:+6.2f}+-{ee*100:.2f}' for x, ee in zip(GRID, e))


# ---------- load
data = {}
for v, files in visit_files().items():
    R, nint = median_ramp(files)
    NEFF = nint*2/np.pi if WEIGHT_N else 1.0
    X = R - R[:1] + (R[1] - R[0])
    X = bad_fix(X)
    colsum = (X[1] - X[0]).sum(0)
    lit = np.where(colsum > 300)[0]
    data[v] = design(X, max(lit.min(), 16), min(lit.max(), 500))
    print(v, len(data[v]['y']), flush=True)
vis = sorted(data)
Ds = [data[v] for v in vis]
log(f'group differences used while the +-{REACH} row, +-1 column neighbourhood is below LFILL')
log(f'{len(vis)} exposures, {sum(len(d["y"]) for d in Ds)} pixel group differences (centred), rows 6-25, below {LFILL/1e3:.0f} kDN')
C_BOX = np.array([0.15621, 0.00915, 0.04069])
log(f'reference, 3-column full-height boxes (frame_onset): {fmtc(C_BOX)}   (Q/X - 1, % at '
    + ' '.join(f'{x/1e3:.0f}k' for x in GRID) + ')')

res = {}
for mode in ('C0', 'M1', 'M2'):
    p, cov, chi, n = fit(Ds, mode)
    res[mode] = (p, cov, chi, n)
    log(f'\n{mode}: chi2/n {chi/n:.4f} (n {n}), curve from pixels: {fmtc(p[:NC], curve_err(p, cov))}')
    if mode != 'C0':
        e = np.sqrt(np.diag(cov))
        for name in OFFS:
            for m in range(1, M + 1):
                ia = NC + NAMES.index(f'a {name} m{m}')
                ib = NC + NAMES.index(f'b {name} m{m}')
                s = (f'  {name:7s} m{m}: a {p[ia]:+.4f}+-{e[ia]:.4f}  b {p[ib]:+.4f}+-{e[ib]:.4f}')
                log(s)
        if mode == 'M2':
            # eta per offset, from the flow at a typical contrast (m terms combined at u = 0.3 vs 0.1)
            for name in OFFS:
                ga = sum(p[NC + NAMES.index(f'a {name} m{m}')]*(0.3**m - 0.1**m) for m in range(1, M + 1))
                gb = sum(p[NC + NAMES.index(f'b {name} m{m}')]*(0.3**m - 0.1**m) for m in range(1, M + 1))
                log(f'  {name:7s}: eta (received / sent, 18 vs 6 kDN) = {gb/ga:+.3f}')
        cc = cov/np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        log('  largest |correlation| of curve terms with migration terms: '
            + ' '.join(f'c{i}:{np.nanmax(np.abs(cc[i, NC:])):.2f}' for i in range(NC)))

# residual by distance from the column peak: rate-weighted mean fractional residual (1e-4) per group-difference index
log('\nmean fractional residual of the group differences (1e-4 of the pixel rate), by rows from the column peak, '
    'group-difference index 1 / 2 / 3+ (a level-only curve with no migration leaves a pattern here)')
for mode in ('C0', 'M1', 'M2'):
    p = res[mode][0]
    out = []
    for cls, f in (('peak', lambda d: d == 0), ('1 off', lambda d: d == 1), ('2-3 off', lambda d: (d >= 2) & (d <= 3))):
        vals = []
        for kk in (0, 1, 2):
            num = den = 0.0
            for d in Ds:
                r = d['yd'] - d['Ad'] @ p
                m_ = f(d['dist']) & ((d['k'] == kk) if kk < 2 else (d['k'] >= 2))
                num += r[m_].sum()
                den += d['F'][m_].sum()
            vals.append(num/max(den, 1)*1e4)
        out.append(f'{cls} ' + '/'.join(f'{x:+.1f}' for x in vals))
    log(f'  {mode}: ' + '   '.join(out))

# hold-out: fit without TRAPPIST-1 and WASP-39, chi2 on them
tr = [data[v] for v in vis if not v.startswith(HELD)]
te = [data[v] for v in vis if v.startswith(HELD)]
log(f'\nhold-out: fit on {len(tr)} exposures, test on {len(te)} (TRAPPIST-1, WASP-39)')
for mode in ('C0', 'M1', 'M2'):
    p, cov, chi, n = fit(tr, mode)
    chi_te = sum(((d['y'] - d['A'] @ p)**2).sum() for d in te)
    n_te = sum(len(d['y']) for d in te)
    log(f'  {mode}: curve {fmtc(p[:NC])}; held-out chi2/n {chi_te/n_te:.4f}')
np.savez(OUT/f'joint_migration_explore{f"_R{REACH}" if REACH != 2 else ""}.npz', names=np.array(NAMES), visits=np.array(vis),
         **{f'p_{k}': v[0] for k, v in res.items()}, **{f'cov_{k}': v[1] for k, v in res.items()})
(OUT/f'joint_migration_explore{"_N" if WEIGHT_N else ""}{f"_R{REACH}" if REACH != 2 else ""}.txt').write_text('\n'.join(lines) + '\n')
