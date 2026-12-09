"""Figure for model_lineage.md: the transfer law and the passed-on fraction of the earlier model
(pixel_subpix.py, flatW) and of the physical model (pixel_phys.py, p3 and k1), on one axis.
  python prism_multi/doc/model_math/fig_lineage.py   (from validation/)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, 'prism_multi')
import prism_colsum_lc as C

OUT = 'runs/prism_multi/pixel/'
NREF = 7e4
LAMP = C.own_curve('lamp')


def cheb_H(x):
    T = [np.ones_like(x), x]
    for _ in range(5):
        T.append(2*x*T[-1] - T[-2])
    return np.stack([T[k] - (-1)**k - (-1)**(k - 1)*k**2*(x + 1) for k in range(2, 7)], -1)


def response(N, a):
    return N + cheb_H(2*N/NREF - 1) @ a


sig = lambda v: 1/(1 + np.exp(-v))
N = np.linspace(0, 66.29e3, 400)
# earlier model, flatW: s(Q) = a Q/WREF + b (-ln(1 - rho_s u) - rho_s u), u = Q/W (log of the fit)
W, WREF = 66.29e3, 6.5e4
a_, b_, r_ = 0.0227, 0.2080, 0.8431
s_flat = a_*N/WREF + b_*(-np.log1p(-r_*N/W) - r_*N/W)
# p3: alpha W_y c, c = N/NREF (electrons), alpha 0.9995, l_y 0.324
s_p3 = 0.9995*np.exp(-1/0.324)*N/NREF
# k1: k_y c, c = 1 - (1 - G/V0)^p
h = np.load(OUT + 'phys_k1.npz')['h']
ky, V0, pw = 3*sig(h[6]), 5.5e4*(1 + np.exp(h[13])), 0.1 + 0.9*sig(h[14])
G = response(N, h[:5])
s_k1 = ky*(1 - (1 - np.clip(G/V0, 0, 0.999))**pw)
print(f'k1: k_y {ky:.3f}, V0 {V0:.0f}, p {pw:.3f}')
for f in (0.25, 0.5, 0.75, 0.9, 1.0):
    i = np.argmin(abs(N - f*W))
    print(f'  {f:.2f} W: flatW {s_flat[i]:.3f}  p3 {s_p3[i]:.3f}  k1 {s_k1[i]:.3f}  (G {G[i]/1e3:.1f} kDN)')

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(wspace=0.28))
a = ax[0]
a.plot(N/1e3, s_flat, color='#222222', lw=2.2, label='earlier model: boundary shift s(Q)')
a.plot(N/1e3, s_k1, color='#0072B2', lw=2.2, label='physical k1: k_y c(G(N)), depletion width')
a.plot(N/1e3, s_p3, color='#0072B2', lw=1.6, ls='--', label='physical p3: α W_y N/NREF, electrons')
a.set_xlabel('charge held by the pixel, N (lamp-linearised kDN)')
a.set_ylabel('transfer coefficient per unit contrast')
a.set_title('What a pixel\'s charge does to its boundary', fontsize=10, loc='left')
a.legend(frameon=False, fontsize=8, loc='upper left')
a = ax[1]
Cx = np.linspace(0, 15e3, 300)
a.plot(Cx/1e3, 0.423 + 0.300*(1 - np.exp(-Cx/2963)), color='#222222', lw=2.2,
       label='earlier model: κ₀ + A₂(1 − e^(−C/L₂)), shared')
a.plot(Cx/1e3, 0.5131 + 0.2993*(1 - np.exp(-Cx/2853)), color='#0072B2', lw=2.2,
       label='physical k1: ρ₀ + A₂(1 − e^(−C/L₂)), shared')
a.axhline(0.79, color='#0072B2', lw=1.4, ls='--', label='physical p3: ρ constant')
a.set_ylim(0, 1)
a.set_xlabel('charge the pixel has spilled since it filled, C (kDN)')
a.set_ylabel('fraction passed on')
a.set_title('What a full pixel passes on', fontsize=10, loc='left')
a.legend(frameon=False, fontsize=8, loc='lower right')
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.savefig('prism_multi/doc/model_math/fig_lineage.png', dpi=150, bbox_inches='tight')
print('saved')
