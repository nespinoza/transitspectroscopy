"""Is a pixel's response bend tied to its flat field? Lamp check, no science fit.

The science fits miss a detector-fixed pattern (halo_direction.py, b2): pixels that collect less light than
their neighbours slow down more as they fill. Here, on the lamp ramps (lamp_response_pixels.py: every pixel
with its own response G_i, three epochs), per pixel:
  flat   f = F_i / median of F over columns j+-1..4 of the same row (excluding j) - 1   (local, as in the science)
  bend   s(N) = G_i'(N)/G_i'(1 kDN), relative to the same local median          (free of the light degeneracy)
Correlation and slope ds/df at N = 15, 30, 40 kDN, using pixels the lamp drives beyond N + 5 kDN, per epoch;
and whether the flat pattern itself repeats between epochs and matches the science light pattern.
  python prism_multi/lamp_flat_response.py   (from validation/)
Output: runs/prism_multi/pixel/lamp_flat_response.txt, prism_multi/doc/pixel/lamp_flat_response.png
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path('runs/prism_multi/pixel')
NREF, NG = 7e4, 110
z = np.load(OUT/'lamp_response.npz')
rows, cols, A, reach = z['rows'], z['cols'], z['A'], z['reach']
NR, NC = len(rows), len(cols)
EPOCHS = [str(e) for e in z['epochs']]


def cheb_H(x):
    T = [np.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return np.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def slope(a, N):
    return 1 + ((cheb_H(np.full(len(a), 2*(N + 25.)/NREF - 1)) - cheb_H(np.full(len(a), 2*(N - 25.)/NREF - 1)))
                * a).sum(-1)/50.


def local(M):
    """Value relative to the median of columns j+-1..4 in the same row, minus 1."""
    out = np.full_like(M, np.nan)
    for j in range(NC):
        nb = [jj for jj in range(j - 4, j + 5) if jj != j and 0 <= jj < NC]
        out[:, j] = M[:, j]/np.nanmedian(M[:, nb], axis=1) - 1
    return out


NS = (15e3, 30e3, 40e3)
FL, SL, RE = [], [], []
for e in range(3):
    R = reach[e].reshape(NR, NC)
    FL.append(local(R))
    s = {}
    for N in NS:
        v = (slope(A[e], N)/slope(A[e], 1e3)).reshape(NR, NC)
        v = np.where(R > N + 5e3, v, np.nan)
        s[N] = local(v)
    SL.append(s)
    RE.append(R)
lines = ['per-pixel response bend against the flat field, lamp ramps (FLAT5), rows '
         f'{rows[0]}-{rows[-1]}, columns {cols[0]}-{cols[-1]}',
         '  flat f: light relative to the neighbouring columns; bend s(N) = G\'(N)/G\'(1 kDN) relative to the neighbours',
         f'  flat pattern repeats between epochs: r = '
         + ', '.join(f'{np.corrcoef(*(np.r_[FL[a][np.isfinite(FL[a]) & np.isfinite(FL[b])]] for _ in [0]), FL[b][np.isfinite(FL[a]) & np.isfinite(FL[b])])[0, 1]:+.2f}'
                     for a, b in ((0, 1), (1, 2), (0, 2)))
         + f'; spread of f (robust) {1.4826*np.nanmedian(np.abs(FL[1] - np.nanmedian(FL[1])))*100:.1f}%',
         f'  {"N":>6s} {"epoch":>6s} {"pixels":>7s} {"r(f, s)":>8s} {"ds/df":>14s} {"bend spread":>11s}']
fmean = np.nanmean(np.stack(FL), 0)
for N in NS:
    for e in range(3):
        f, s = FL[e], SL[e][N]
        ok = np.isfinite(f) & np.isfinite(s) & (np.abs(f) < 0.2) & (np.abs(s) < 0.05)
        b = np.polyfit(f[ok], s[ok], 1)
        res = s[ok] - np.polyval(b, f[ok])
        eb = np.sqrt(np.sum(res**2)/(ok.sum() - 2)/np.sum((f[ok] - f[ok].mean())**2))
        lines.append(f'  {N/1e3:5.0f}k {EPOCHS[e]:>6s} {ok.sum():7d} {np.corrcoef(f[ok], s[ok])[0, 1]:+8.2f} '
                     f'{b[0]:+8.4f}+-{eb:.4f} {1.4826*np.median(np.abs(s[ok] - np.median(s[ok])))*100:10.2f}%')
    # epoch-averaged bend against the epoch-averaged flat (noise of the bend averages down)
    sm = np.nanmean(np.stack([SL[e][N] for e in range(3)]), 0)
    ok = np.isfinite(fmean) & np.isfinite(sm) & (np.abs(fmean) < 0.2) & (np.abs(sm) < 0.05)
    b = np.polyfit(fmean[ok], sm[ok], 1)
    lines.append(f'  {N/1e3:5.0f}k {"mean":>6s} {ok.sum():7d} {np.corrcoef(fmean[ok], sm[ok])[0, 1]:+8.2f} {b[0]:+8.4f}')

# does the lamp flat match the science light pattern (local, core rows of a bright visit)?
z1 = np.load(OUT/'medians.npz')
sr = list(z1['rows'])
for k in ('wasp39', 'trappist1a'):
    X = z1[k].astype(float)
    Fs = X[1] - X[0]
    Fl = local(Fs[[sr.index(r) for r in rows]])
    ok = np.isfinite(Fl) & np.isfinite(fmean) & (Fs[[sr.index(r) for r in rows]] > 3e3) & (np.abs(Fl) < 0.3)
    lines.append(f'  lamp flat against the local light pattern of {k} (pixels above 3 kDN per group): '
                 f'r = {np.corrcoef(fmean[ok], Fl[ok])[0, 1]:+.2f}, slope {np.polyfit(fmean[ok], Fl[ok], 1)[0]:+.2f}, '
                 f'{ok.sum()} pixels')
txt = '\n'.join(lines)
print(txt)
(OUT/'lamp_flat_response.txt').write_text(txt + '\n')

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
for a, N in zip(ax, NS):
    sm = np.nanmean(np.stack([SL[e][N] for e in range(3)]), 0)
    ok = np.isfinite(fmean) & np.isfinite(sm) & (np.abs(fmean) < 0.2) & (np.abs(sm) < 0.05)
    a.plot(fmean[ok]*100, sm[ok]*100, '.', ms=2, alpha=0.3, color='0.4')
    q = np.quantile(fmean[ok], np.linspace(0, 1, 11))
    bx = [(np.median(fmean[ok][(fmean[ok] >= q[i]) & (fmean[ok] <= q[i + 1])]),
           np.median(sm[ok][(fmean[ok] >= q[i]) & (fmean[ok] <= q[i + 1])])) for i in range(10)]
    bx = np.array(bx)
    a.plot(bx[:, 0]*100, bx[:, 1]*100, 'o-', color='C3', ms=5)
    a.axhline(0, color='0.6', lw=0.8)
    a.axvline(0, color='0.6', lw=0.8)
    a.set_ylim(-2, 2)
    a.set_xlim(-10, 10)
    a.set_title(f'slope at {N/1e3:.0f} kDN relative to 1 kDN ({ok.sum()} pixels)', loc='left', fontsize=10)
    a.set_xlabel('lamp flat: light against neighbouring columns (%)')
ax[0].set_ylabel('response slope against neighbouring columns (%)')
fig.tight_layout()
o = Path('prism_multi/doc/pixel/lamp_flat_response.png')
fig.savefig(o, dpi=110)
print('saved', o)
