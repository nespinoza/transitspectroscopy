"""Beyond the trained level: does WASP-39 b (never trained on) prefer the pixel term held constant, scaled with level,
or replaced by the average? Its light is constant over a ramp, so the corrected group differences should be equal.
Statistic per pixel: the last valid group difference over the first, minus 1, on the exposure's median ramp, only where
the option matters (level > cap). Run after untrained_pixels.py (from validation/)."""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402

m = ChargeResponse.load('runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits')
K, a = np.array(m.pixel_knots), m.pixel_coeffs
has = (a != 0).any(-1)
cap = np.where(np.isfinite(m.pixel_cap) & has, m.pixel_cap, 0)
av = np.load('runs/prism_multi/untrained/average_term.npz')
print('row 15, columns 118-134, trained level (kDN):', (cap[11, 118:135]/1e3).round(1))
print('row 14:', (cap[10, 118:135]/1e3).round(1), '\nrow 16:', (cap[12, 118:135]/1e3).round(1))
X = np.asarray(np.load('runs/wasp39/prism_chresp/state_exposure.npz')['median_ramp'], float)
st = m.prepare(X, origin=(958, 1024))
M = m.charge_moved(X, st)[:, 4:28]
ok = st.valid
Xw = X[:, 4:28]
c = sum(cn*(Xw/m.scale)**(n + 1) for n, cn in enumerate(m.curve))


def f(Y, how):
    Yc = np.minimum(Y, cap)
    g = lambda Z: sum(a[..., j]*np.maximum(Z - k, 0)/1e4 for j, k in enumerate(K))
    if how == 'none':
        return 0*Y
    if how == 'held':
        return g(Yc)
    if how == 'scaled':
        return g(Yc)*Y/np.maximum(Yc, 1)
    if how == 'extrapolated':
        return g(Y)
    h = lambda Z: np.interp(Z, np.r_[0, av['level']], np.r_[0, av['median']*1e-3])
    return g(Yc) + h(Y) - h(Yc)


n = ok.sum(0)
use = (n >= 2) & (Xw[1] - Xw[0] > 1500)
last = np.maximum(n - 1, 0)
top = np.take_along_axis(Xw, (last + 1)[None], 0)[0]
print('\npixels: median and rms (1.48 MAD) over pixels of last/first valid group difference - 1, x 1e-3')
sets = {'trained to its level': use & (cap >= top), 'above by 2-10 kDN, trained > 5': use & (top > cap + 2e3)
        & (top <= cap + 1e4) & (cap > 5e3), 'above by > 10 kDN, trained > 5': use & (top > cap + 1e4) & (cap > 5e3),
        'trained < 5 kDN or no term': use & (cap <= 5e3) & (top > 1e4)}
out = {}
for how in ('none', 'held', 'scaled', 'extrapolated', 'held + average'):
    Q = Xw*(1 + c + f(Xw, how))
    G = np.diff(Q, axis=0) - M
    out[how] = np.take_along_axis(G, last[None], 0)[0]/G[0] - 1
for name, g in sets.items():
    print(f'  {name}: {g.sum()} pixels, median trained {np.median(cap[g])/1e3:.0f}, reached {np.median(top[g])/1e3:.0f} kDN')
    for how, v in out.items():
        v = 1e3*v[g]
        print(f'      {how:16s} {np.median(v):+7.2f}  {1.4826*np.median(abs(v - np.median(v))):6.2f}   rms about 0 (clipped) '
              f'{np.sqrt(np.mean(np.clip(v, -40, 40)**2)):.2f}')

g = sets['above by 2-10 kDN, trained > 5']
rng = np.random.default_rng(2)
h, s, e = (1e3*np.clip(out[k][g], -.04, .04) for k in ('held', 'scaled', 'extrapolated'))
i = rng.integers(0, len(h), (5000, len(h)))
for nm, v in (('scaled', s), ('extrapolated', e)):
    d = np.sqrt((v[i]**2).mean(1)) - np.sqrt((h[i]**2).mean(1))
    print(f'{nm} - held, rms about 0: {np.sqrt((v**2).mean()) - np.sqrt((h**2).mean()):+.2f}, 95 % {np.percentile(d, 2.5):+.2f}'
          f' to {np.percentile(d, 97.5):+.2f}; pixels closer to 0: {(abs(v) < abs(h)).sum()} of {len(h)}')

# change of the depth from held to scaled: first-order, charge in transit = (1 - depth) x charge
D = 0.0213
sm = np.load('runs/wasp39/prism_chresp/state_exposure.npz')
sat = (sm['saturated'] > 0.5*sm['integrations'])[:, 4:28]
up = np.cumsum(sat, 0) == 0
b = np.load('runs/wasp39/prism_chresp/spec_chresp_box_seg002_00000.npz')
x, w, t = b['x'].astype(int), b['wavelengths'], b['trace']
ap = np.zeros(cap.shape, bool)
ap[:, x] = abs(np.arange(4, 28)[:, None] - t) < 10.5
wl = np.full(512, np.nan)
wl[x] = w
cc = lambda Y: sum(cn*(Y/m.scale)**(k + 1) for k, cn in enumerate(m.curve))
Q = Xw*(1 + c + f(Xw, 'held'))
Y = Xw.copy()
for _ in range(60):
    Y = Q*(1 - D)/(1 + cc(Y) + f(Y, 'held'))
nn = up.sum(0)
good = ap & (nn > 1) & np.isfinite(Xw).all(0) & (Xw[1] > Xw[0])


def slope(Z, how):
    q = Z*(1 + cc(Z) + f(Z, how))
    v = (np.take_along_axis(q, np.maximum(nn - 1, 0)[None], 0)[0] - q[0])/np.maximum(nn - 1, 1)
    return np.where(good, v, 0).sum(0)


print('\ndepth, scaled - held (ppm):')
for lo, hi in ((.6, .9), (.9, 1.3), (1.3, 2.), (2., 2.7), (2.7, 3.5), (3.5, 4.2), (4.2, 5.3)):
    J = (wl > lo) & (wl < hi)
    d = 1e6*(slope(Y, 'held')/slope(Xw, 'held') - slope(Y, 'scaled')/slope(Xw, 'scaled'))
    B = 1e6*(slope(Y, 'held')[J].sum()/slope(Xw, 'held')[J].sum() - slope(Y, 'scaled')[J].sum()/slope(Xw, 'scaled')[J].sum())
    print(f'  {lo}-{hi} um: band {B:+6.1f}; columns rms {np.sqrt(np.nanmean(d[J]**2)):5.0f}, largest {np.nanmax(abs(d[J])):5.0f}')

# ---- column-to-column zig-zag of the measured depths (box, rates of the JWST ramp fit), before and after the change
import glob  # noqa: E402
F, tt = [], []
for fn in sorted(glob.glob('runs/wasp39/prism_chresp/spec_chresp_box_seg00?_*.npz')):
    z = np.load(fn)
    if not F:
        print('\nspectra keys', z.files)
    F.append(z['flux'] if 'flux' in z.files else z[[k for k in z.files if z[k].ndim == 2][0]])
F = np.concatenate(F)
W = np.nanmedian(F, 1)
white = np.nansum(F, 1)
white = white/np.median(white[:3000])
n_ = len(F)
sm_ = np.convolve(white, np.ones(101)/101, 'same')
inn = np.where(sm_[200:-200] < 1 - 0.0195)[0] + 200
a0, a1 = inn[0] + 300, inn[-1] - 300
hw = inn[-1] - inn[0]
o1 = np.arange(max(1500, inn[0] - 6000), inn[0] - 1500)
o2 = np.arange(inn[-1] + 1500, min(n_ - 100, inn[-1] + 6000))
print('in', a0, a1, 'out', o1[[0, -1]], o2[[0, -1]])
md = lambda k: np.nanmean(np.clip(F[k], *np.nanpercentile(F[k], [.5, 99.5], axis=0)), 0)
mid = (a0 + a1)/2
f1, f2 = md(o1), md(o2)
base = f1 + (f2 - f1)*(mid - o1.mean())/(o2.mean() - o1.mean())
dep = 1e6*(1 - md(np.arange(a0, a1))/base)
err = 1e6*np.nanstd(np.diff(F[o1], axis=0), 0)/2**.5/base*(1/(a1 - a0) + 1/(len(o1) + len(o2)))**.5
dd = {k: 1e6*(slope(Y, 'held')/slope(Xw, 'held') - slope(Y, k)/slope(Xw, k))[x]
      for k in ('scaled', 'extrapolated', 'none', 'held + average')}
hp = lambda v: v[1:-1] - .5*(v[:-2] + v[2:])
print('zig-zag: depth of a column minus the mean of its neighbours, 1.48 MAD (rms) ppm; photon-like error of it')
for lo, hi in ((.6, .9), (.9, 1.3), (1.3, 2.), (2., 2.7), (2.7, 3.5)):
    J = ((w > lo) & (w < hi))[1:-1]
    s_ = lambda v: f'{1.4826*np.nanmedian(abs(v[J] - np.nanmedian(v[J]))):4.0f} ({np.nanstd(v[J]):4.0f})'
    e_ = np.sqrt(err[1:-1]**2 + .25*(err[:-2]**2 + err[2:]**2))
    r = np.corrcoef(hp(dep)[J], hp(dd['scaled'])[J])[0, 1]
    sl = (hp(dep)[J]*hp(dd['scaled'])[J]).sum()/(hp(dd['scaled'])[J]**2).sum()
    print(f'  {lo}-{hi}: now {s_(hp(dep))}  ' + '  '.join(f'{k} {s_(hp(dep + v))}' for k, v in dd.items())
          + f'  error {np.nanmedian(e_[J]):.0f}; r(zig-zag, change) {r:+.2f}, slope {sl:+.2f}')
np.savez('runs/prism_multi/untrained/zigzag.npz', w=w, dep=dep, err=err, **{k.replace(' ', ''): v for k, v in dd.items()})
