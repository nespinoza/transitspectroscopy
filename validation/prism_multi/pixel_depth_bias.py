"""Transit-depth bias of the pipeline treatments, with a physical-model fit as the simulator.

The held-out fit of a pixel_phys.py run (light per pixel, walls, first group, offsets) generates the
ramps of the visit out of transit; scaling the light by (1 - depth) gives the in-transit ramps (the
same charge physics). Each ramp treatment of pixel_crds_compare.py (CRDS linearity with or without
saturation growth, the shared lamp curve) gives a rate per pixel; their sum over the rows of a column
is the column flux, and 1 - F_in/F_out the measured depth. Depth error = measured - injected (ppm).
The physical model itself is not shown: inverted with the same model it recovers the depth exactly,
so the test only says how wrong a straight-line treatment is when the charge physics is real.
  python prism_multi/pixel_depth_bias.py <phys tag> <run args of that tag ...>   (from validation/)
Output: prism_multi/doc/pixel/depth_bias_<tag>.png and runs/prism_multi/pixel/depth_bias_<tag>.txt
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

TAG, RUNARGS = sys.argv[1], sys.argv[2:]
OUT = Path('runs/prism_multi/pixel')
z = np.load(OUT/f'phys_{TAG}.npz')

# ---- the physical model (pixel_phys.py up to the fit), with the options of the run
sys.argv = ['pixel_phys.py', '_depth', '0'] + RUNARGS
src = open('prism_multi/pixel_phys.py').read().split('# ---------------------------------------------------------------- fit')[0]
P = {'__name__': 'pp', '__file__': 'prism_multi/pixel_phys.py'}
exec(compile(src, 'prism_multi/pixel_phys.py', 'exec'), P)
jnp, predict = P['jnp'], P['predict']
FG = float(np.median(z['test_fg'])) if 'test_fg' in z.files else float(next(ln.rsplit('first group ', 1)[1].split()[0] for ln in open(OUT/f'phys_{TAG}.log')
                if 'held-out' in ln and 'first group' in ln))
lam, wqT, off, h = z['test_light'], z['test_wq'], z['test_off'], jnp.asarray(z['h'])
ng = z['test_model'].shape[0]


def ramps(depth):
    S, _, _ = predict(jnp.asarray(lam*(1 - depth)), jnp.asarray(wqT), h, (FG - 1)*100, ng)
    return np.asarray(S) + off


# ---- the ramp treatments of pixel_crds_compare.py on simulated ramps
sys.argv = ['pixel_crds_compare.py', TAG]
src = open('prism_multi/pixel_crds_compare.py').read().split('lines = [')[0]
Q = {'__name__': 'cc'}
exec(compile(src, 'prism_multi/pixel_crds_compare.py', 'exec'), Q)
rows, cols = Q['rows'], Q['cols']


def rates(X, grow, kind):
    """Slope per pixel (linearised DN per group) of the line through the kept groups."""
    Q['X'] = X                                   # flags() and crds_model() read the global X
    M, keep, n = Q['crds_model'](grow, kind)
    f, _ = Q['curve'](kind)
    Y = f(X)
    g = np.arange(1, ng + 1, dtype=float)[:, None, None]
    w = keep.astype(float)
    gm = (w*g).sum(0)/np.maximum(n, 1)
    ym = (w*Y).sum(0)/np.maximum(n, 1)
    sl = (w*(g - gm)*(Y - ym)).sum(0)/np.maximum((w*(g - gm)**2).sum(0), 1e-9)
    return np.where(n == 1, (w*Y).sum(0), sl), keep


TREAT = [('CRDS linearity, saturation grown to neighbours (pipeline default)', 1, 'crds', '#D55E00', '-'),
         ('CRDS linearity, own saturation only', 0, 'crds', '#CC79A7', '--'),
         ('lamp curve, saturation grown', 1, 'lamp', '#009E73', ':')]
D0 = 0.007                                       # TRAPPIST-1 b, ~0.7 %
DEPTHS = np.linspace(0.001, 0.010, 37)
X0 = ramps(0.)
out = {}
lines = [f'injected depth {D0*1e6:.0f} ppm into phys_{TAG} ({str(z["test"])}); depth error per column (ppm)']
for lab, grow, kind, *_ in TREAT:
    r0, k0 = rates(X0, grow, kind)
    r1, k1 = rates(ramps(D0), grow, kind)
    err = (1 - r1.sum(0)/r0.sum(0) - D0)*1e6
    sweep = []
    for d in DEPTHS:
        rd, _ = rates(ramps(d), grow, kind)
        sweep.append((1 - rd.sum(0)/r0.sum(0) - d)*1e6)
    out[lab] = err, np.array(sweep), (k0 != k1).any(0).sum(0)
    lines.append(f'{lab}: median |error| {np.median(np.abs(err)):.0f}, max {np.abs(err).max():.0f} ppm; '
                 f'columns with a group kept differently in transit {int(((k0 != k1).any(0)).any(0).sum())}')
txt = '\n'.join(lines)
print(txt)
(OUT/f'depth_bias_{TAG}.txt').write_text(txt + '\n')

# ---- plot
wl = Q['C'].wavelengths(cols)
xax = np.where(np.isfinite(wl), wl, np.nan)       # columns without a wavelength are left out
xlab = 'wavelength (µm)'
peak = X0.max(0).max(0)
fig, ax = plt.subplots(3, 1, figsize=(9, 10.5), gridspec_kw=dict(height_ratios=[1, 2.2, 2.2], hspace=0.4))
a = ax[0]
a.plot(xax, peak/1e3, 'o-', color='#222222', ms=4)
a.axhline(53, color='0.5', lw=0.8, ls='--')
a.text(xax[0], 53.5, 'pixels fill (~53 kDN)', fontsize=8, color='0.4', va='bottom')
a.set_ylabel('brightest pixel,\nlast group (kDN)')
a.set_title('Recorded counts of the core pixel at the end of the ramp', fontsize=10, loc='left')
a = ax[1]
a.axhspan(-30, 30, color='#0072B2', alpha=0.10, lw=0)
a.axhspan(-10, 10, color='#0072B2', alpha=0.15, lw=0)
a.text(xax[0], 31, '±30 ppm', fontsize=8, color='#0072B2', ha='left', va='bottom')
a.text(xax[0], 11, '±10 ppm', fontsize=8, color='#0072B2', ha='left', va='bottom')
a.axhline(0, color='0.5', lw=0.8)
SHOW = [t for t in TREAT if t[1] == 1]           # own-saturation-only: up to 3000 ppm, in the table
for lab, _, _, c, ls in SHOW:
    a.plot(xax, out[lab][0], ls, color=c, lw=2, marker='o', ms=4, label=lab)
a.set_ylabel('measured - injected depth (ppm)')
a.set_title(f'Depth error per column for a {D0*100:.1f}% transit (TRAPPIST-1 b); the physical model '
            'recovers 0 by construction', fontsize=10, loc='left')
a.legend(frameon=False, fontsize=8, loc='lower left')
a = ax[2]
j = int(np.argmax(np.abs(out[TREAT[0][0]][0])))
a.axhspan(-30, 30, color='#0072B2', alpha=0.10, lw=0)
a.axhspan(-10, 10, color='#0072B2', alpha=0.15, lw=0)
a.axhline(0, color='0.5', lw=0.8)
for lab, _, _, c, ls in SHOW:
    a.plot(DEPTHS*100, out[lab][1][:, j], ls, color=c, lw=2, label=lab)
a.set_xlabel('injected depth (%)')
a.set_ylabel('measured - injected depth (ppm)')
a.set_title(f'Same, against injected depth, column {cols[j]}'
            + (f' ({wl[j]:.3f} µm)' if np.isfinite(wl[j]) else '')
            + ': TRAPPIST-1 planets span 0.3-0.8%', fontsize=10, loc='left')
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
ax[0].set_xlabel(xlab)
ax[1].set_xlabel(xlab)
fig.suptitle(f'{"TRAPPIST-1, jw09256 o013" if str(z["test"]) == "trappist1new" else str(z["test"])}: '
             'transit injected into the physical-model ramps, recovered with straight-line ramp fits',
             fontsize=11, y=0.995)
o = Path('prism_multi/doc/pixel')/f'depth_bias_{TAG}.png'
fig.savefig(o, dpi=110, bbox_inches='tight')
print('saved', o)
