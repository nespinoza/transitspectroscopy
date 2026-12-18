"""Ideas from Poisson_CCD (Argyriou et al. 2023), used without any tracing, tested on the collecting-surface model.

1. One depletion law for the response curve and the wells. Debiasing by the recorded level X shrinks the depletion
   region; the diode capacitance rises as C/C0 = (1 - X/X0)^-beta, which gives the response curve
       Q(X) = X0/(1 - beta) [1 - (1 - X/X0)^(1 - beta)]         (dQ/dX = C/C0; beta = 1: -X0 ln(1 - X/X0)).
   The same shrinkage sets how much a pixel's well flattens, so its edges move by one amplitude times
       f_w(X) = 1 - (1 - X/X0)^beta     (depletion width lost)     or     f_c(X) = (1 - X/X0)^-beta - 1  (capacitance gained).
   Curve and wells then share X0, beta: 2 shape parameters + 1 amplitude instead of 3 + 3 polynomial coefficients.
2. A response per pixel: each pixel's curve is the common one scaled by (1 + d_p), with a Gaussian prior on d_p of
   width sigma (CRDS pixel-to-pixel spread of the curve is ~15-24% of the curve; sigma = 0.2 is the guide). The data
   term is normalised so that the global fit has chi2/n = 1 (the scatter is systematics, not photon noise). The d_p
   fitted on the training targets are applied to the held-out targets (same detector pixels).
3. Deflection that changes along the spectrum: in PRISM a column is a wavelength, and the depth where light makes
   charge changes strongly with wavelength in HgCdTe, so the row-edge wells get an amplitude 1 + b1 t + b2 t^2 per
   power, t = (column - 256)/256.
Everything comes from one set of whitened columns per exposure (curve powers u^1..u^K, well powers rows/cols m 1..K,
coupling terms, wells x t, t^2), so any law is a fixed linear combination of them; fits use Gram matrices.
Same data, validity, noise model and held-out split as joint_depletion.py.
  python prism_multi/joint_shared_law.py   (from validation/)
Output: runs/prism_multi/diff/joint_shared_law.txt, .npz
"""
from pathlib import Path

import numpy as np

import depletion_model as DM
import flow_law as FL
import joint_depletion as JD

OUT = Path('runs/prism_multi/diff')
SC, K, MI = 6e4, 6, 2
GRID = np.array([5, 10, 20, 30])*1e3
UU = np.array([5, 10, 20, 30, 38])*1e3
lines = []
# column layout of the basis
C_CUR = list(range(K))                                                # curve: -d(X u^n), n = 1..K
C_WR = list(range(K, 2*K))                                            # row-edge wells, m = 1..K
C_WC = list(range(2*K, 3*K))                                          # column-edge wells
C_IR = list(range(3*K, 3*K + MI))                                     # coupling rows m 1..MI
C_IC = list(range(3*K + MI, 3*K + 2*MI))                              # coupling cols
C_T1 = list(range(3*K + 2*MI, 3*K + 2*MI + 3))                        # row wells x t, m 1..3
C_T2 = list(range(3*K + 2*MI + 3, 3*K + 2*MI + 6))                    # row wells x t^2
NP = 3*K + 2*MI + 6


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def whiten_ids(P, y, cols):
    """As JD.whiten, also returning the pixel id (row of the 4-27 array * 512 + column) of every whitened row."""
    ok, sel, F = P['ok'], P['sel'], P['F']
    nk = ok.sum(0)
    raw = np.stack([y] + cols, -1)
    ids = np.arange(sel.size).reshape(sel.shape)
    yw, Aw, pw = [], [], []
    for n in np.unique(nk[sel]):
        m = sel & (nk == n)
        V = np.moveaxis(raw[:n][:, m], 0, 1)
        S = np.zeros((m.sum(), n, n))
        i = np.arange(n)
        S[:, i, i] = np.maximum(F[m], 0)[:, None]/JD.GAIN + 2*JD.RN**2
        S[:, i[:-1], i[1:]] = S[:, i[1:], i[:-1]] = -JD.RN**2
        L = np.linalg.cholesky(S)
        U = np.linalg.solve(L, V)
        o = np.linalg.solve(L, np.ones((m.sum(), n, 1)))
        U = U - o*((o*U).sum(1, keepdims=True)/(o*o).sum(1, keepdims=True))
        yw.append(U[..., 0].ravel())
        Aw.append(U[..., 1:].reshape(-1, U.shape[-1] - 1))
        pw.append(np.repeat(ids[m], n))
    if not yw:                                   # nothing selected (e.g. a faint visit whose only 'lit' pixels are flagged)
        return dict(y=np.zeros(0), A=np.zeros((0, len(cols))), pid=np.zeros(0, int))
    return dict(y=np.concatenate(yw), A=np.concatenate(Aw), pid=np.concatenate(pw))


def design(P):
    X, F = P['X'], P['F']
    dX = np.diff(X, axis=0)
    u = X/SC
    cur = [-np.diff(X*u**n, axis=0) for n in range(1, K + 1)]
    W = DM.depletion_terms(X, F, K, 'edge')
    I = DM.ipc_terms(X, F, MI)
    t = ((np.arange(X.shape[-1]) - 256)/256.)[None, None]
    cols = (cur + [W[('rows', m)] for m in range(1, K + 1)] + [W[('cols', m)] for m in range(1, K + 1)]
            + [I[('rows', m)] for m in range(1, MI + 1)] + [I[('cols', m)] for m in range(1, MI + 1)]
            + [W[('rows', m)]*t for m in (1, 2, 3)] + [W[('rows', m)]*t**2 for m in (1, 2, 3)])
    D = whiten_ids(P, dX, cols)
    B = np.column_stack([D['y'], D['A']])
    D['G'] = B.T @ B
    D['n'] = len(D['y'])
    return D


def gsum(Ds):
    return sum(d['G'] for d in Ds), sum(d['n'] for d in Ds)


def fitG(G, T, o):
    """Fit q in theta = o + T q from a Gram matrix [y A]^T [y A]; returns q, chi2."""
    Gyy, GAy, GAA = G[0, 0], G[1:, 0], G[1:, 1:]
    r = GAy - GAA @ o
    M = T.T @ GAA @ T
    q = np.linalg.solve(M, T.T @ r) if T.shape[1] else np.zeros(0)
    th = o + T @ q
    return q, Gyy - 2*th @ GAy + th @ GAA @ th


def chiG(G, n, th):
    return (G[0, 0] - 2*th @ G[1:, 0] + th @ G[1:, 1:] @ th)/n


def evaluate(name, Gall, nall, Gtr, Gte, nte, T, o, npar=None, extra=''):
    q, c2 = fitG(Gall, T, o)
    qt, _ = fitG(Gtr, T, o)
    th, tht = o + T @ q, o + T @ qt
    log(f'{name:44s} {npar if npar is not None else T.shape[1]:4d} {c2/nall:8.5f} {chiG(Gte, nte, tht):9.5f}   '
        + ' '.join(f'{curve(th[C_CUR], x)*100:+5.2f}' for x in GRID) + extra)
    return th


def curve(c, X):
    return sum(cn*(X/SC)**(n + 1) for n, cn in enumerate(c))


def hpoly(a, X):
    return sum(cn*(X/SC)**(n + 1) for n, cn in enumerate(a))


def polyfit_u(f, deg=K, umax=0.72):
    """Coefficients a_1..a_deg of sum a_n u^n fitted to f(u) on [0, umax] (no constant term)."""
    u = np.linspace(0, umax, 400)[1:]
    V = np.stack([u**n for n in range(1, deg + 1)], -1)
    return np.linalg.lstsq(V, f(u), rcond=None)[0]


def law(X0, beta):
    """Curve coefficients (Q/X - 1 = sum c u^n) and well shapes f_w, f_c as polynomials in u."""
    x0 = X0/SC

    def qrel(u):
        z = u/x0
        Q = -x0*np.log1p(-z) if abs(beta - 1) < 1e-9 else x0/(1 - beta)*(1 - (1 - z)**(1 - beta))
        return Q/u - 1
    cw = polyfit_u(lambda u: 1 - (1 - u/x0)**beta)
    cc = polyfit_u(lambda u: (1 - u/x0)**(-beta) - 1)
    return polyfit_u(qrel), cw, cc


def T_of(P, cols):
    T = np.zeros((P, len(cols)))
    T[cols, np.arange(len(cols))] = 1
    return T


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    data = {}
    for v in vis:
        data[v] = design(JD.prepare(v, vf))
        print(v, data[v]['n'], flush=True)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    Gall, nall = gsum([data[v] for v in vis])
    Gtr, _ = gsum([data[v] for v in istr])
    Gte, nte = gsum([data[v] for v in iste])
    o0 = np.zeros(NP)
    E = (Gall, nall, Gtr, Gte, nte)
    log(f'{len(vis)} exposures, {nall} pixel group differences; held out TRAPPIST-1 + WASP-39; '
        'box curve +1.31 +2.65 +5.46 +8.55 % at 5/10/20/30 kDN')
    log(f'\n{"model":44s} {"npar":>4s} {"chi2/n":>8s} {"held-out":>9s}   curve % 5/10/20/30 kDN')
    pc3 = C_CUR[:3]
    wr3, wc3 = C_WR[:3], C_WC[:3]
    ipc = C_IR + C_IC
    ref = {'R0 poly curve + row wells m1-3': pc3 + wr3,
           'R1 poly curve + row+col wells m1-3': pc3 + wr3 + wc3,
           'R2 poly curve + row wells + coupling': pc3 + wr3 + ipc,
           'R3 poly curve(6) + row wells(6)': C_CUR + C_WR}
    TH = {}
    for name, cols in ref.items():
        TH[name] = evaluate(name, *E, T_of(NP, cols), o0)

    # --- 1. one depletion law (X0, beta) for the curve and the wells
    log('\n1. one depletion law: curve Q(X) from C/C0 = (1 - X/X0)^-beta; wells A f(X) with the same X0, beta')
    X0s = np.array([45, 50, 60, 75, 100, 130, 190, 300, 600, 1500])*1e3
    betas = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0])
    scans = {k: np.full((len(X0s), len(betas)), np.inf) for k in ('curve only', 'curve law + free wells',
                                                                   'shared f_w', 'shared f_c')}
    LAW = {}
    for i, X0 in enumerate(X0s):
        for j, b in enumerate(betas):
            c, cw, cc = law(X0, b)
            LAW[(i, j)] = (c, cw, cc)
            o = o0.copy()
            o[C_CUR] = c
            scans['curve only'][i, j] = fitG(Gall, np.zeros((NP, 0)), o)[1]
            scans['curve law + free wells'][i, j] = fitG(Gall, T_of(NP, wr3), o)[1]
            for key, cf in (('shared f_w', cw), ('shared f_c', cc)):
                T = np.zeros((NP, 1))
                T[C_WR, 0] = cf
                scans[key][i, j] = fitG(Gall, T, o)[1]
    best = {}
    for key, s in scans.items():
        i, j = np.unravel_index(np.argmin(s), s.shape)
        best[key] = (i, j)
        log(f'  scan {key:24s}: best X0 {X0s[i]/1e3:6.0f} kDN, beta {betas[j]:.2f}, chi2/n {s[i, j]/nall:.5f}')
    for key, (i, j) in best.items():
        c, cw, cc = LAW[(i, j)]
        o = o0.copy()
        o[C_CUR] = c
        if key == 'curve only':
            T, npar = np.zeros((NP, 0)), 2
        elif key == 'curve law + free wells':
            T, npar = T_of(NP, wr3), 5
        else:
            T = np.zeros((NP, 1))
            T[C_WR, 0] = cw if key == 'shared f_w' else cc
            npar = 3
        th = evaluate(f'law: {key} (X0 {X0s[i]/1e3:.0f}k, b {betas[j]:.2f})', *E, T, o, npar)
        TH[key] = th
        log('      edge move H_rows at 5/10/20/30/38 kDN: '
            + ' '.join(f'{hpoly(th[C_WR], x):+.4f}' for x in UU) + ' px')
    # same-law check with the reference: the free-well H of R0 against the law shapes
    log('      reference R0 H_rows at 5/10/20/30/38 kDN: '
        + ' '.join(f'{hpoly(TH["R0 poly curve + row wells m1-3"][C_WR], x):+.4f}' for x in UU) + ' px')

    # --- 3. deflection that changes along the spectrum
    log('\n3. row-well amplitude varying with column (wavelength): H(u) (1 + b1 t + b2 t^2) per power')
    for name, cols in (('W1 R0 + wells x t', pc3 + wr3 + C_T1), ('W2 R0 + wells x t, t^2', pc3 + wr3 + C_T1 + C_T2),
                       ('W3 R2 + wells x t, t^2', pc3 + wr3 + ipc + C_T1 + C_T2)):
        th = evaluate(name, *E, T_of(NP, cols), o0)
        TH[name] = th
        rows = []
        for col in (60, 150, 256, 350, 450):
            t = (col - 256)/256
            a = th[wr3] + th[C_T1]*t + th[C_T2]*t**2
            rows.append(f'col {col}: {hpoly(a, 20e3):+.4f}')
        log('      H_rows at 20 kDN by column: ' + ', '.join(rows))

    # --- 2. response per pixel with a prior
    log('\n2. response per pixel: curve x (1 + d_p), prior d_p ~ N(0, sigma^2); data term normalised to chi2/n = 1 '
        'of the global fit')
    res2 = {}
    for base in ('R0 poly curve + row wells m1-3', 'R1 poly curve + row+col wells m1-3',
                 'R2 poly curve + row wells + coupling'):
        cols = ref[base]
        T = T_of(NP, cols)
        for sig in (0.05, 0.1, 0.2, 0.4):
            out = per_pixel(data, vis, istr, iste, T, cols, sig, base)
            res2[(base, sig)] = out
    np.savez(OUT/'joint_shared_law.npz', X0s=X0s, betas=betas, **{f'scan_{k.replace(" ", "_")}': s/nall
                                                                   for k, s in scans.items()},
             **{f'th_{i}': th for i, th in enumerate(TH.values())}, th_names=np.array(list(TH)),
             **{f'd_{i}': r['d'] for i, r in enumerate(res2.values())},
             d_names=np.array([f'{b} | {s}' for b, s in res2]))
    (OUT/'joint_shared_law.txt').write_text('\n'.join(lines) + '\n')


def per_pixel(data, vis, istr, iste, T, cols, sig, base, iters=3):
    """Global q (theta = T q) and per-pixel d_p (curve scale - 1), alternating on the curve column."""
    NPIX = 24*512

    def solve(vlist, q0):
        th = T @ q0
        GAA = sum(data[v]['G'][1:, 1:] for v in vlist)
        GAy = sum(data[v]['G'][1:, 0] for v in vlist)
        n = sum(data[v]['n'] for v in vlist)
        s2 = (sum(data[v]['G'][0, 0] for v in vlist) - 2*th @ GAy + th @ GAA @ th)/n
        lam = s2/sig**2
        a = np.zeros(NPIX)
        b = np.zeros((NPIX, T.shape[1]))
        r = np.zeros(NPIX)
        for v in vlist:
            d = data[v]
            g = d['A'][:, C_CUR] @ th[C_CUR]                          # this pixel's curve column
            AT = d['A'] @ T
            a += np.bincount(d['pid'], g*g, NPIX)
            r += np.bincount(d['pid'], g*d['y'], NPIX)
            for k in range(T.shape[1]):
                b[:, k] += np.bincount(d['pid'], g*AT[:, k], NPIX)
        w = 1/(a + lam)
        M = T.T @ GAA @ T - (b*w[:, None]).T @ b
        rhs = T.T @ GAy - (b*w[:, None]).T @ r
        q = np.linalg.solve(M, rhs)
        dp = w*(r - b @ q)
        return q, dp, a

    def chi(vlist, q, dp):
        th = T @ q
        tot, n = 0.0, 0
        for v in vlist:
            d = data[v]
            g = d['A'][:, C_CUR] @ th[C_CUR]
            res = d['y'] - d['A'] @ th - dp[d['pid']]*g
            tot += (res**2).sum()
            n += len(res)
        return tot/n

    q = fitG(gsum([data[v] for v in vis])[0], T, np.zeros(T.shape[0]))[0]
    for _ in range(iters):
        q, dp, a = solve(vis, q)
    qt = fitG(gsum([data[v] for v in istr])[0], T, np.zeros(T.shape[0]))[0]
    for _ in range(iters):
        qt, dpt, at = solve(istr, qt)
    th = T @ q
    seen = a > 0
    c_all, c_te = chi(vis, q, dp), chi(iste, qt, dpt)
    log(f'  {base[:36]:36s} sigma {sig:4.2f}: chi2/n {c_all:.5f}, held-out {c_te:.5f}  '
        f'curve ' + ' '.join(f'{curve(th[C_CUR], x)*100:+5.2f}' for x in GRID)
        + f'  rms d_p {np.sqrt(np.mean(dp[seen]**2)):.3f} ({seen.sum()} px)')
    txt = []
    for nm, cc in (('H_rows', C_WR[:3]), ('H_cols', C_WC[:3])):
        if any(c in cols for c in cc):
            txt.append(f'{nm} 5/10/20/30/38k ' + ' '.join(f'{hpoly(th[cc], x):+.4f}' for x in UU))
    for nm, cc in (('coupling rows', C_IR), ('coupling cols', C_IC)):
        if any(c in cols for c in cc):
            txt.append(f'{nm} % 5/10/20/30/38k ' + ' '.join(f'{hpoly(th[cc], x)*100:+.3f}' for x in UU))
    if txt:
        log('      ' + '; '.join(txt))
    return dict(q=q, d=dp, a=a, qt=qt, dt=dpt, chi=c_all, chi_te=c_te)


if __name__ == '__main__':
    main()
