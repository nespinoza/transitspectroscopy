"""Is the response G(N) the same for every pixel? Test on the in-flight lamp ramps (uniform light).

With uniform light the contrast c is (nearly) the same in neighbouring pixels, so no charge moves and a
lamp ramp measures the response alone. Every lit pixel is fitted with the basis of pixel_phys.py:

  X_g = b + G(F g),  G(N) = N + sum_{k=2..6} a_k H_k(2N/70 kDN - 1),  g = 1..110

(b: zero point; F: light per group; H_k: Chebyshev with value and slope at N = 0 removed). Two fits:
  per pixel   own a_2..a_6, F, b for every pixel
  global      one set a_2..a_6 for all pixels, own F and b (alternating least squares)
Compared per coefficient (spread over pixels against the noise of one fit, and repeatability between
the lamp epochs 2024-08, 2025-08, 2026-08), and as G(N) at fixed charges (where the coefficients are
degenerate, beyond the ~20 kDN the lamp reaches, G(N) is what is constrained).
  python prism_multi/lamp_response_pixels.py   (from validation/)
Output: runs/prism_multi/pixel/lamp_response.npz and .txt, prism_multi/doc/pixel/lamp_response.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import minimize_scalar

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/prism_multi/pixel')
NREF, NG = 7e4, 110
ROWS = np.arange(9, 21)                     # interior of the lit slit image (edges have a gradient)
COLS = np.arange(16, 336)                   # the columns of the science medians
DARK = np.arange(0, 5)                      # background rows, unlit
EPOCHS = ('2024', '2025', '2026')
NCHK = (5e3, 10e3, 15e3, 20e3)
g = np.arange(1, NG + 1, dtype=float)


def cheb_H(x):
    T = [np.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return np.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def design(F):
    N = F*g
    return N, np.c_[np.ones(NG), cheb_H(2*N/NREF - 1)]


def fit_pixel(y):
    """Own a_k: returns (a, F, b, rms, covariance of a)."""
    F0 = (y[9] - y[0])/9

    def chi(F):
        N, A = design(F)
        return np.sum((y - N - A @ np.linalg.lstsq(A, y - N, rcond=None)[0])**2)
    F = minimize_scalar(chi, bounds=(0.85*F0, 1.15*F0), method='bounded', options=dict(xatol=1e-4*F0)).x
    N, A = design(F)
    p = np.linalg.lstsq(A, y - N, rcond=None)[0]
    r = y - N - A @ p
    s2 = np.sum(r**2)/(NG - 7)
    cov = s2*np.linalg.pinv(A.T @ A)[1:, 1:]
    return p[1:], F, p[0], np.sqrt(s2), cov


def fit_given_a(y, a):
    """Shared a_k: own F and b."""
    F0 = (y[9] - y[0])/9

    def resid(F):
        N = F*g
        m = N + cheb_H(2*N/NREF - 1) @ a
        return y - m - np.mean(y - m)
    F = minimize_scalar(lambda F: np.sum(resid(F)**2), bounds=(0.85*F0, 1.15*F0), method='bounded',
                        options=dict(xatol=1e-4*F0)).x
    r = resid(F)
    N = F*g
    return F, np.mean(y - N - cheb_H(2*N/NREF - 1) @ a), np.sqrt(np.sum(r**2)/(NG - 2))


lm = np.load('runs/prism_multi/brainstorm/lamp_meds.npz')
res = {}
for e in EPOCHS:
    d = lm[e].astype(float)                                          # (110, 32, 512) raw medians
    d = d - np.median(d[:, DARK], axis=1, keepdims=True)              # drifts common to a column
    Y = d[:, ROWS][:, :, COLS].reshape(NG, -1).T                      # (pixels, groups)
    ok = (Y[:, 9] - Y[:, 0] > 9*40)                                   # lit: > 40 DN per group
    P = [fit_pixel(y) if o else None for y, o in zip(Y, ok)]
    A = np.array([p[0] if p else np.full(5, np.nan) for p in P])
    Fp = np.array([p[1] if p else np.nan for p in P])
    rms_p = np.array([p[3] if p else np.nan for p in P])
    sig_a = np.array([np.sqrt(np.diag(p[4])) if p else np.full(5, np.nan) for p in P])
    # global: alternate shared a and per-pixel F, b
    a = np.nanmedian(A, 0)
    for it in range(12):
        FB = [fit_given_a(y, a) if o else (np.nan, np.nan, np.nan) for y, o in zip(Y, ok)]
        Fg = np.array([f[0] for f in FB])
        Ns = Fg[ok][:, None]*g[None]
        Hs = cheb_H(2*Ns/NREF - 1)                                    # (pix, groups, 5)
        yy = Y[ok] - Ns
        yy = yy - yy.mean(1, keepdims=True)
        Hc = Hs - Hs.mean(1, keepdims=True)
        a = np.linalg.lstsq(Hc.reshape(-1, 5), yy.ravel(), rcond=None)[0]
    rms_g = np.array([f[2] for f in FB])
    reach = Fg*NG
    res[e] = dict(A=A, sig_a=sig_a, a=a, Fp=Fp, Fg=Fg, rms_p=rms_p, rms_g=rms_g, reach=reach, ok=ok)
    if e == '2025':
        Y_last = Y
    print(e, 'lit pixels', ok.sum(), 'reach median', np.nanmedian(reach), flush=True)

shape = (len(ROWS), len(COLS))


def Gdev(a, N):
    return cheb_H(2*np.asarray(N)/NREF - 1) @ a


def slope(a, N):
    """G'(N): counts per electron at charge N."""
    N = np.asarray(N, float)
    return 1 + (Gdev(a, N + 25.) - Gdev(a, N - 25.))/50.


def rel_slope(A, N, N0=1e3):
    """G'(N)/G'(N0) for one or many coefficient sets: free of the light-slope degeneracy."""
    return slope(A.T, N)/slope(A.T, N0) if A.ndim > 1 else slope(A, N)/slope(A, N0)


def rsd(v):
    v = v[np.isfinite(v)]
    return 1.4826*np.median(np.abs(v - np.median(v)))


def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return np.corrcoef(x[m], y[m])[0, 1], int(m.sum())


lines = ['Response G(N) from the lamp ramps (FLAT5, 110 groups, uniform light), rows 9-20, columns 16-335',
         'X_g = b + G(F g), G(N) = N + sum a_k H_k(2N/70 kDN - 1); per-pixel fit against one global G']
for e in EPOCHS:
    r = res[e]
    lines.append(f'  {e}: lit pixels {r["ok"].sum()}, charge reached at group 110: median {np.nanmedian(r["reach"])/1e3:.1f} kDN '
                 f'(10-90% {np.nanpercentile(r["reach"], 10)/1e3:.1f}-{np.nanpercentile(r["reach"], 90)/1e3:.1f}); '
                 f'rms about the fit: per pixel {np.nanmedian(r["rms_p"]):.2f} DN, global {np.nanmedian(r["rms_g"]):.2f} DN')
lines.append('\nper coefficient (epoch 2025): global value; per-pixel values: median, spread over pixels (robust), '
             'median noise of one fit, spread/noise; repeatability of a pixel\'s value between epochs (r)')
lines.append(f'  {"":4s} {"global":>9s} {"median":>9s} {"spread":>9s} {"noise":>9s} {"ratio":>6s}   '
             f'{"r 24-25":>8s} {"r 25-26":>8s} {"r 24-26":>8s}')
for k in range(5):
    r = res['2025']
    ak = r['A'][:, k]
    rr = [corr(res[a]['A'][:, k], res[b]['A'][:, k])[0] for a, b in (('2024', '2025'), ('2025', '2026'), ('2024', '2026'))]
    lines.append(f'  a_{k + 2} {r["a"][k]:9.1f} {np.nanmedian(ak):9.1f} {rsd(ak):9.1f} {np.nanmedian(r["sig_a"][:, k]):9.1f} '
                 f'{rsd(ak)/np.nanmedian(r["sig_a"][:, k]):6.2f}   ' + ' '.join(f'{v:8.2f}' for v in rr))
lines.append('  (coefficients in DN: the H_k are dimensionless; over the lamp range they are strongly correlated)')
lines.append('  correlation between the coefficients in one per-pixel fit (median pixel, 2025):')
ib = int(np.nanargmin(np.abs(res['2025']['reach'] - np.nanmedian(res['2025']['reach']))))
_, Fb, _, _, covb = fit_pixel(Y_last[ib])
cr = covb/np.sqrt(np.outer(np.diag(covb), np.diag(covb)))
for k in range(5):
    lines.append('    ' + ' '.join(f'{v:+.3f}' for v in cr[k]))
lines.append('  the coefficients are not determined one by one: the lamp reaches ~20 kDN of the 70 kDN domain,'
             ' and a 2-3% change of the light trades against the curve. The comparison that is free of this is'
             ' the shape: the relative slope below.')
lines.append('\nrelative slope G\'(N)/G\'(1 kDN) (counts per electron at N, relative to near zero charge), 2025:')
lines.append(f'  {"N (kDN)":8s} {"global":>8s} {"pixels: median":>15s} {"spread":>8s} {"noise":>8s} {"ratio":>6s}  '
             f'{"r 24-25":>8s} {"r 25-26":>8s} {"r 24-26":>8s}   lamp curve   k1')
RS = {}
for N in NCHK:
    for e in EPOCHS:
        v = rel_slope(res[e]['A'], N)
        v[~(res[e]['reach'] > N)] = np.nan
        RS[e, N] = v
    noise = rsd(RS['2025', N] - RS['2026', N])/np.sqrt(2)
    rr = [corr(RS[a, N], RS[b, N])[0] for a, b in (('2024', '2025'), ('2025', '2026'), ('2024', '2026'))]
    lines.append(f'  {N/1e3:8.0f} {rel_slope(res["2025"]["a"], N):8.4f} {np.nanmedian(RS["2025", N]):15.4f} '
                 f'{rsd(RS["2025", N]):8.4f} {noise:8.4f} {rsd(RS["2025", N])/noise:6.2f}  '
                 + ' '.join(f'{v:8.2f}' for v in rr) + '   ' + 'LAMPCURVE' + f'{N:.0f}' + '   ' + 'K1SLOPE' + f'{N:.0f}')
lines.append('\nthe same as G(N) per pixel minus the global G(N), at fixed charge (pixels that reach it), DN:')
lines.append(f'  {"N (kDN)":8s} {"pixels":>7s} {"spread":>8s} {"noise":>8s} {"ratio":>6s}  {"r 24-25":>8s} {"r 25-26":>8s} {"r 24-26":>8s}   global G - N')
DG = {}
for N in NCHK:
    for e in EPOCHS:
        r = res[e]
        H = cheb_H(np.array([2*N/NREF - 1]))[0]
        dg = (r['A'] - r['a'][None]) @ H
        dg[~(r['reach'] > N)] = np.nan
        DG[e, N] = dg
        r.setdefault('sdg', {})[N] = np.sqrt(np.einsum('i,pij,j->p', H, np.array([np.diag(s**2) for s in r['sig_a']]), H))
    r = res['2025']
    # noise of G(N) from the full covariance of one fit is not stored; use the spread between epochs instead
    d12 = DG['2025', N] - DG['2026', N]
    rr = [corr(DG[a, N], DG[b, N])[0] for a, b in (('2024', '2025'), ('2025', '2026'), ('2024', '2026'))]
    lines.append(f'  {N/1e3:8.0f} {np.isfinite(DG["2025", N]).sum():7d} {rsd(DG["2025", N]):8.1f} {rsd(d12)/np.sqrt(2):8.1f} '
                 f'{rsd(DG["2025", N])/(rsd(d12)/np.sqrt(2)):6.2f}  ' + ' '.join(f'{v:8.2f}' for v in rr)
                 + f'   {Gdev(r["a"], N):+.0f}')
lines.append('  (noise: half the epoch-to-epoch difference, scaled by 1/sqrt 2; ratio > 1 and r > 0 mean real pixel differences)')
# compare with the lamp curve and with k1's G
L = C.own_curve('lamp')
def inv_lamp(Q):
    x = np.array(Q, float)
    for _ in range(30):
        x = x - (L(x) - Q)/((L(x + 1.) - L(x - 1.))/2.)
    return x
hk1 = np.load(OUT/'phys_k1.npz')['h'][:5]
lines.append('\nglobal G(N) - N from the lamps against the lamp curve and the fitted k1 response (DN):')
for N in NCHK:
    lines.append(f'  N {N/1e3:4.0f} kDN: lamps 2024/2025/2026 ' + ' '.join(f'{Gdev(res[e]["a"], N):+6.0f}' for e in EPOCHS)
                 + f'; lamp curve {inv_lamp(N) - N:+6.0f}; k1 {Gdev(hk1, N):+6.0f}')
# in the core rows of the science patch
ri = [list(ROWS).index(r_) for r_ in (14, 15, 16)]
for N in (10e3, 15e3):
    m = DG['2025', N].reshape(shape)
    lines.append(f'  per-pixel G - global at {N/1e3:.0f} kDN, rows 14-16 x columns 90-125: spread {rsd(m[ri][:, 74:110].ravel()):.1f} DN, '
                 f'range {np.nanpercentile(m[ri][:, 74:110], 2):+.0f} .. {np.nanpercentile(m[ri][:, 74:110], 98):+.0f} DN')
def lamp_rel(N, N0=1e3):
    d = lambda n: (inv_lamp(n + 25.) - inv_lamp(n - 25.))/50.
    return d(N)/d(N0)
for N in NCHK:
    lines = [ln.replace('LAMPCURVE' + f'{N:.0f}', f'{lamp_rel(N):.4f}').replace('K1SLOPE' + f'{N:.0f}', f'{rel_slope(hk1, N):.4f}') for ln in lines]
for N in (10e3, 15e3):
    m = RS['2025', N].reshape(shape)
    lines.append(f'  relative slope at {N/1e3:.0f} kDN, rows 14-16 x columns 90-125 (2025): spread {rsd(m[ri][:, 74:110].ravel()):.4f}, '
                 f'2-98% {np.nanpercentile(m[ri][:, 74:110], 2):.4f} .. {np.nanpercentile(m[ri][:, 74:110], 98):.4f}')
txt = '\n'.join(lines)
print(txt)
(OUT/'lamp_response.txt').write_text(txt + '\n')
np.savez(OUT/'lamp_response.npz', rows=ROWS, cols=COLS, epochs=EPOCHS,
         A=np.stack([res[e]['A'] for e in EPOCHS]), a_global=np.stack([res[e]['a'] for e in EPOCHS]),
         reach=np.stack([res[e]['reach'] for e in EPOCHS]))

# ---------------------------------------------------------------- plot
fig = plt.figure(figsize=(13, 9.5))
gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=0.45, wspace=0.45)
r = res['2025']
for k in range(5):
    a_ = fig.add_subplot(gs[0, k])
    v = r['A'][:, k]
    lo, hi = np.nanpercentile(v, [2, 98])
    a_.hist(v[np.isfinite(v)], bins=50, range=(lo, hi), color='#94A6BE')
    a_.axvline(r['a'][k], color='#0072B2', lw=2, label='global')
    nz = np.nanmedian(r['sig_a'][:, k])
    a_.axvspan(r['a'][k] - nz, r['a'][k] + nz, color='#0072B2', alpha=0.15, lw=0, label='±noise of one fit')
    a_.set_title(f'a_{k + 2} (DN)', fontsize=10)
    a_.set_xlabel('per-pixel value', fontsize=8)
    if k == 0:
        a_.legend(fontsize=7, frameon=False)
    a_.spines[['top', 'right']].set_visible(False)
a_ = fig.add_subplot(gs[1, :2])
Ns = np.linspace(0, 20e3, 100)
idx = np.where(np.isfinite(r['A'][:, 0]) & (r['reach'] > 20e3))[0][::40]
for i in idx:
    a_.plot(Ns/1e3, Gdev(r['A'][i], Ns), color='0.6', lw=0.6, alpha=0.6)
a_.plot(Ns/1e3, Gdev(r['a'], Ns), color='#0072B2', lw=2.5, label='global (lamp)')
a_.plot(Ns/1e3, inv_lamp(Ns) - Ns, color='#E69F00', lw=1.8, ls='--', label='lamp curve')
a_.plot(Ns/1e3, Gdev(hk1, Ns), color='#D55E00', lw=1.8, ls=':', label='k1 response')
a_.set_xlabel('charge N (kDN)')
a_.set_ylabel('G(N) - N (DN)')
a_.set_title('Per-pixel responses (grey, every 40th pixel) and the global one', fontsize=10, loc='left')
a_.legend(fontsize=8, frameon=False)
a_.spines[['top', 'right']].set_visible(False)
a_ = fig.add_subplot(gs[1, 2:4])
x, y = DG['2025', 15e3], DG['2026', 15e3]
m = np.isfinite(x) & np.isfinite(y)
a_.plot(x[m], y[m], '.', ms=2, color='#0072B2', alpha=0.4)
lim = np.nanpercentile(np.abs(np.r_[x[m], y[m]]), 99)
a_.plot([-lim, lim], [-lim, lim], color='0.5', lw=0.8)
a_.set_xlim(-lim, lim)
a_.set_ylim(-lim, lim)
a_.set_xlabel('per-pixel G - global at 15 kDN, lamp 2025 (DN)')
a_.set_ylabel('the same, lamp 2026 (DN)')
a_.set_title(f'Does a pixel\'s departure repeat? r = {corr(x, y)[0]:.2f}', fontsize=10, loc='left')
a_.spines[['top', 'right']].set_visible(False)
a_ = fig.add_subplot(gs[1, 4])
im = a_.imshow(DG['2025', 15e3].reshape(shape), aspect='auto', cmap='RdBu_r', vmin=-1.5*lim, vmax=1.5*lim,
               extent=[COLS[0] - 0.5, COLS[-1] + 0.5, ROWS[-1] + 0.5, ROWS[0] - 0.5], interpolation='nearest')
a_.set_title('map at 15 kDN (2025)', fontsize=10, loc='left')
a_.set_xlabel('column')
a_.set_ylabel('row')
fig.colorbar(im, ax=a_, pad=0.02, label='DN')
fig.suptitle('Lamp ramps (uniform light): one response per pixel against one for all', fontsize=12, y=0.995)
o = Path('prism_multi/doc/pixel/lamp_response.png')
fig.savefig(o, dpi=110, bbox_inches='tight')
print('saved', o)
