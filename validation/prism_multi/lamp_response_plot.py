"""Plot of lamp_response_pixels.py in terms of the shape of G, free of the light-slope degeneracy:
the relative slope G'(N)/G'(3 kDN) per pixel, against the noise of one epoch and between epochs.
  python prism_multi/lamp_response_plot.py   (from validation/)
Output: prism_multi/doc/pixel/lamp_response.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.argv = ['x']
exec(open('prism_multi/lamp_response_pixels.py').read().split("lm = np.load(")[0])
z = np.load('runs/prism_multi/pixel/lamp_response.npz')
A, R, ag = z['A'], z['reach'], z['a_global']
L = C.own_curve('lamp')


def slope(a, N):
    d = lambda n: cheb_H(np.array([2*n/NREF - 1]))[0] @ a.T
    return 1 + (d(N + 25.) - d(N - 25.))/50.


def rel(a, N, N0=3e3):
    return slope(a, N)/slope(a, N0)


NS = (5e3, 10e3, 20e3, 30e3, 40e3, 50e3)
fig, ax = plt.subplots(2, 3, figsize=(13, 7.6), gridspec_kw=dict(hspace=0.45, wspace=0.3))
rows_ = []
for q, N in enumerate((10e3, 20e3, 40e3)):
    v = [rel(A[e], N) for e in range(3)]
    for e in range(3):
        v[e][~(R[e] > 1.05*N)] = np.nan
    m = np.isfinite(v[1]) & np.isfinite(v[2])
    x, y = v[1][m], v[2][m]
    nz = 1.4826*np.median(np.abs((x - y) - np.median(x - y)))/np.sqrt(2)
    a = ax[0, q]
    lo, hi = np.percentile(x, [1, 99])
    a.hist(x, bins=50, range=(lo, hi), color='#94A6BE', density=True, label='pixels, lamp 2025')
    xx = np.linspace(lo, hi, 200)
    a.plot(xx, np.exp(-0.5*((xx - np.median(x))/nz)**2)/(nz*np.sqrt(2*np.pi)), color='#D55E00', lw=1.8,
           label='noise of one epoch')
    a.axvline(rel(ag[1], N), color='#0072B2', lw=2, label='global fit')
    a.set_title(f'N = {N/1e3:.0f} kDN: {m.sum()} pixels', fontsize=10, loc='left')
    a.set_xlabel("G'(N)/G'(3 kDN)")
    if q == 0:
        a.legend(fontsize=7.5, frameon=False)
    b = ax[1, q]
    b.plot(x, y, '.', ms=2.5, color='#0072B2', alpha=0.4)
    b.plot([lo, hi], [lo, hi], color='0.5', lw=0.8)
    b.set_xlim(lo, hi)
    b.set_ylim(lo, hi)
    b.set_xlabel('lamp 2025')
    b.set_ylabel('lamp 2026')
    b.set_title(f'same pixel, two epochs: Spearman {spearmanr(x, y)[0]:.2f}', fontsize=10, loc='left')
    for s_ in (a, b):
        s_.spines[['top', 'right']].set_visible(False)
fig.suptitle("Is the response the same in every pixel? Lamp ramps, relative slope G'(N)/G'(3 kDN) "
             '(counts per electron at N, relative to near zero charge)', fontsize=11.5, y=0.995)
fig.savefig('prism_multi/doc/pixel/lamp_response.png', dpi=110, bbox_inches='tight')
print('saved')
