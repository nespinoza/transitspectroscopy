"""The shape of a pixel's own departure from the common response curve.

A pure scale of the curve (1 + d_p) fits well where a pixel's levels are covered but extrapolates badly from low to
high level (pixel_scale_transfer.py). In CRDS the pixel-to-pixel spread of Q/X - 1 grows with level and then flattens
(0024: 0.23, 0.73, 1.02, 1.15 % at 2.5, 10, 20, 35 kDN; 0022 half that), while the pixel order is kept. So each pixel
gets one coefficient d_p on a fixed shape f(u) (Q_p = X (1 + curve(u) + d_p f(u))), shapes:
  scale   f = the common curve itself (previous model)
  u       f = u
  sqrt    f = sqrt(u)                                    (fitted as a polynomial u..u^6 on [0, 0.7])
  pc22    f = first principal component of the CRDS 0022 pixel deviations (polynomial u..u^6)
  pc24    f = the same from CRDS 0024
f normalised so that the CRDS 0022 pixels have robust rms coefficient 1 (scale: prior 0.2 as before); prior width
sigma = 0.5, 1, 2 of that. Global model: profile row-edge light, wells + coupling 1 and 2 rows (joint_light_share.py
base). Scored on the usual held-out split and on the A/B halves both ways.
  python prism_multi/pixel_shape.py   (from validation/)
Output: runs/prism_multi/diff/pixel_shape.txt, .npz
"""
from pathlib import Path

import numpy as np
from astropy.io import fits

import flow_law as FL
import joint_depletion as JD
import joint_light_share as LS
import joint_shared_law as SL

OUT = Path('runs/prism_multi/diff')
REF = Path.home()/'crds_cache/references/jwst/nirspec'
NPIX = 24*512
lines = []
XS = np.array([1, 2.5, 5, 7.5, 10, 15, 20, 25, 30, 35, 38])*1e3


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def crds_dev(f, off):
    c = fits.getdata(REF/f'jwst_nirspec_linearity_{f}.fits', 'COEFFS').astype(float)[:, off + FL.RW, 1024:1536]
    c = c[:, 4:20, 40:300].reshape(c.shape[0], -1)
    Q = np.stack([sum(c[m]*x**m for m in range(1, len(c)))/(c[1]*x) - 1 for x in XS])
    D = Q - np.nanmedian(Q, 1, keepdims=True)
    ok = np.all(np.isfinite(D), 0) & np.all(np.abs(D) < 0.05, 0)
    return D[:, ok]


def poly(fvals):
    u = XS/SL.SC
    V = np.stack([u**n for n in range(1, SL.K + 1)], -1)
    return np.linalg.lstsq(V, fvals, rcond=None)[0]


def shapes(c_curve):
    D22 = crds_dev('0022', 958)
    D24 = crds_dev('0024', 64)
    u = XS/SL.SC
    out = {}
    for name, f in (('u', u), ('sqrt', np.sqrt(u))):
        out[name] = f
    for name, D in (('pc22', D22), ('pc24', D24)):
        Uu, S, Vt = np.linalg.svd(D, full_matrices=False)
        f = Uu[:, 0]*np.sign(Uu[-1, 0])
        out[name] = f
        log(f'  {name}: first component carries {S[0]**2/(S**2).sum()*100:.1f}% of the CRDS pixel variance; '
            'shape at ' + ', '.join(f'{x/1e3:g}k {v:+.3f}' for x, v in zip(XS, f/f[-1])))
    res = {}
    for name, f in out.items():
        a = np.linalg.lstsq(f[:, None], D22, rcond=None)[0][0]
        w = 1.4826*np.median(np.abs(a - np.median(a)))
        res[name] = poly(f*w)                                         # unit coefficient = CRDS 0022 robust rms
    cc = np.zeros(SL.K)
    cc[:3] = c_curve
    res['scale'] = cc                                                 # curve itself; prior 0.2 below
    return res


def solve(data, vlist, T, gcoef, sig, iters=1):
    """Global q (theta = T q) and per-pixel d_p on the fixed column g = A_cur . gcoef; exact (g fixed)."""
    GAA = sum(data[v]['G'][1:, 1:] for v in vlist)
    GAy = sum(data[v]['G'][1:, 0] for v in vlist)
    n = sum(data[v]['n'] for v in vlist)
    q0 = np.linalg.solve(T.T @ GAA @ T, T.T @ GAy)
    th = T @ q0
    s2 = (sum(data[v]['G'][0, 0] for v in vlist) - 2*th @ GAy + th @ GAA @ th)/n
    lam = s2/sig**2
    a = np.zeros(NPIX)
    b = np.zeros((NPIX, T.shape[1]))
    r = np.zeros(NPIX)
    for v in vlist:
        d = data[v]
        g = d['A'][:, SL.C_CUR] @ gcoef
        AT = d['A'] @ T
        a += np.bincount(d['pid'], g*g, NPIX)
        r += np.bincount(d['pid'], g*d['y'], NPIX)
        for k in range(T.shape[1]):
            b[:, k] += np.bincount(d['pid'], g*AT[:, k], NPIX)
    w = 1/(a + lam)
    q = np.linalg.solve(T.T @ GAA @ T - (b*w[:, None]).T @ b, T.T @ GAy - (b*w[:, None]).T @ r)
    return q, w*(r - b @ q)


def chi(data, vlist, T, q, gcoef, dp):
    th = T @ q
    tot, n = 0.0, 0
    for v in vlist:
        d = data[v]
        res = d['y'] - d['A'] @ th - dp[d['pid']]*(d['A'][:, SL.C_CUR] @ gcoef)
        tot += (res**2).sum()
        n += len(res)
    return tot/n


def main():
    vf = FL.visit_files()
    vis = sorted(vf)
    c_curve = np.load(OUT/'gdiff_newmodels_fit.npz')['i2_all'][SL.C_CUR[:3]]
    SH = shapes(c_curve)
    data = {}
    for v in vis:
        data[v] = LS.design(JD.prepare(v, vf), c_curve)
        print(v, flush=True)
    istr = [v for v in vis if not v.startswith(JD.HELD)]
    iste = [v for v in vis if v.startswith(JD.HELD)]
    z = np.load(OUT/'split_pixel_scales.npz')
    A, B = list(z['A']), list(z['B'])
    splits = {'held-out': (istr, iste), 'A->B': (A, B), 'B->A': (B, A)}
    T = SL.T_of(LS.NP, LS.BASE)
    log(f'\n{"per-pixel shape":22s} {"sigma":>5s}  ' + '  '.join(f'{k:>9s}' for k in splits)
        + '   rms d_p (held-out fit)   A/B agreement r (|d| > 1 sigma)')
    base = []
    for tr, te in splits.values():
        q, _ = SL.fitG(SL.gsum([data[v] for v in tr])[0], T, np.zeros(LS.NP))
        Gte, nte = SL.gsum([data[v] for v in te])
        base.append(SL.chiG(Gte, nte, T @ q))
    log(f'{"none":22s} {"":>5s}  ' + '  '.join(f'{x:9.5f}' for x in base))
    saved = {}
    for name, gc in SH.items():
        for mult in (0.5, 1, 2):
            sig = 0.2*mult if name == 'scale' else mult
            sc, ds = [], {}
            for key, (tr, te) in splits.items():
                q, dp = solve(data, tr, T, gc, sig)
                sc.append(chi(data, te, T, q, gc, dp))
                ds[key] = dp
            dA, dB = ds['A->B'], ds['B->A']
            m = (np.abs(dA) > 0.5*sig) & (np.abs(dB) > 0.5*sig)
            agree = np.corrcoef(dA[m], dB[m])[0, 1] if m.sum() > 10 else np.nan
            seen = ds['held-out'] != 0
            log(f'{name:22s} {sig:5.2f}  ' + '  '.join(f'{x:9.5f}' for x in sc)
                + f'   {np.sqrt(np.mean(ds["held-out"][seen]**2)):.3f}   {agree:+.2f} ({m.sum()} px)')
            saved[f'{name}_{mult}'] = ds['held-out']
    np.savez(OUT/'pixel_shape.npz', **saved, **{f'shape_{k}': v for k, v in SH.items()})
    (OUT/'pixel_shape.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
