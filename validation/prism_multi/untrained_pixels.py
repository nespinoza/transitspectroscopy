"""Pixels the charge-response reference file cannot fully correct: what would an average pixel term do for them?

A pixel's own term f_p was trained up to the level its training light reached (cap_p). Above it f_p is held constant;
pixels without one get the shared curve alone. Two questions:
 1. the average f_p(X) and its spread from pixel to pixel, over pixels trained at least up to X;
 2. what a pixel loses in transit depth without its own term (shared curve alone) or with the average one. Test on
    pixels that do have one: charge -> level with the pixel's own term (truth), back to charge with the substitute,
    slopes in and out of transit, depth error; per pixel and summed over the trace per wavelength bin.
  python prism_multi/untrained_pixels.py     (from validation/, PYTHONPATH=prism_multi)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
from transitspectroscopy.core.charge_response import ChargeResponse  # noqa: E402

m = ChargeResponse.load('runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits')
K, a, cap = np.array(m.pixel_knots), m.pixel_coeffs, np.where(np.isfinite(m.pixel_cap), m.pixel_cap, 0)
has = (a != 0).any(-1)


def f_own(X, a, cap):
    Xc = np.minimum(X, cap)
    return sum(a[..., j]*np.maximum(Xc - k, 0)/1e4 for j, k in enumerate(K))


print('1. f_p(X), pixels trained at least up to X: X, number, mean, median, standard deviation, 1.48 MAD (all x 1e-3)')
LV = np.array([1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])*1e3
avg, sd = [], []
for X in LV:
    g = has & (cap >= X)
    if g.sum() < 10:
        avg.append(np.nan); sd.append(np.nan)
        print(f'   {X/1e3:4.0f} kDN {g.sum():5d}')
        continue
    v = 1e3*f_own(X, a, cap)[g]
    md = np.median(v)
    avg.append(md); sd.append(1.4826*np.median(abs(v - md)))
    print(f'   {X/1e3:4.0f} kDN {g.sum():5d}  {v.mean():+6.2f} {md:+6.2f}  {v.std():6.2f} {sd[-1]:6.2f}   '
          f'error of the mean {v.std()/g.sum()**.5:.2f}')

s = np.load('runs/wasp39/prism_chresp/state_exposure.npz')
sat = s['saturated'] > 0.5*s['integrations']
X = np.asarray(s['median_ramp'], float)[:, 4:28]
sat = sat[:, 4:28]
top = np.where(sat, 0, X).max(0)
b = np.load('runs/wasp39/prism_chresp/spec_chresp_box_seg002_00000.npz')
x, w, t = b['x'].astype(int), b['wavelengths'], b['trace']
rows = np.arange(4, 28)[:, None]
ap = np.zeros_like(has)
ap[:, x] = abs(rows - t) < 10.5
wl = np.full(512, np.nan)
wl[x] = w
light = np.where(ap, X[1] - X[0], 0)
light = np.maximum(light, 0)
print('\n2. WASP-39 b: share of the light in pixels whose highest usable level is within / above their trained range / '
      'no term')
bands = ((.6, .9), (.9, 1.3), (1.3, 2.), (2., 2.7), (2.7, 3.5), (3.5, 4.2), (4.2, 5.3))
for lo, hi in bands:
    J = (wl > lo) & (wl < hi)
    L = light[:, J]
    T, C, H = top[:, J], cap[:, J], has[:, J]
    S = lambda q: 100*L[q].sum()/L.sum()
    print(f'   {lo}-{hi} um: {S(H & (T <= 1.05*C)):5.1f} / {S(H & (T > 1.05*C)):5.1f} / {S(~H):5.2f} %   above range '
          f'by > 2 kDN: {S(H & (T > C + 2e3)):5.1f} %, by > 10 kDN: {S(H & (T > C + 1e4)):5.1f} %   '
          f'top level {T.max()/1e3:.0f} kDN')
np.savez('runs/prism_multi/untrained/average_term.npz', level=LV, median=avg, mad=sd)

print('\n   pixels without a term that hold most light (row, column, wavelength, share of the 1.3-2 um light, top level):')
J = (wl > 1.3) & (wl < 2.)
L = np.where(J & ~has, light, 0)
for i in np.argsort(L.ravel())[::-1][:8]:
    r, c = np.unravel_index(i, L.shape)
    print(f'   {r + 4:3d} {c:4d} {wl[c]:.3f} {100*L[r, c]/light[:, J].sum():5.1f} %  ramp {X[:, r, c].astype(int)}')

print('\n3. how to go beyond the trained level X1: f(X2) from f(X1), pixels trained past X2 (rms of the miss, x 1e-3)')
print('   X1 -> X2      n   zero   average   held constant   scaled X2/X1   best slope of f(X2) on f(X1)')
for X1, X2 in ((5e3, 10e3), (10e3, 20e3), (15e3, 30e3), (20e3, 30e3), (30e3, 40e3), (30e3, 50e3), (40e3, 50e3)):
    g = has & (cap >= X2)
    f1, f2 = 1e3*f_own(X1, a, cap)[g], 1e3*f_own(X2, a, cap)[g]
    r = lambda v: 1.4826*np.median(abs(v))
    print(f'   {X1/1e3:.0f} -> {X2/1e3:.0f} {g.sum():6d} {r(f2):6.2f} {r(f2 - np.median(f2)):8.2f} {r(f2 - f1):12.2f} '
          f'{r(f2 - f1*X2/X1):14.2f} {(f1*f2).sum()/(f1*f1).sum():14.2f}')

# ---- 4. transit depth
DEPTH = 0.0213
curve = np.array(m.curve)


def c_of(X):
    return sum(cn*(X/m.scale)**(n + 1) for n, cn in enumerate(curve))


def slopes(Q, use):
    """last minus first usable read per group (two reads or more), else the first read"""
    n = use.sum(0)
    last = np.take_along_axis(Q, np.maximum(n - 1, 0)[None], 0)[0]
    return np.where(n > 1, (last - Q[0])/np.maximum(n - 1, 1), np.nan)


def level(Q, ftrue):
    """levels whose charge is Q under the pixel's true term (fixed-point iteration)"""
    Y = Q.copy()
    for _ in range(60):
        Y = Q/(1 + c_of(Y) + ftrue(Y))
    return Y


use = np.cumsum(sat, 0) == 0
px = np.array(np.where(ap & (light > 0) & (use.sum(0) > 1) & np.isfinite(X).all(0))).T
R, C = px.T
Xp, up = X[:, R, C], use[:, R, C]
ap_, cp_, hp_ = a[R, C], cap[R, C], has[R, C]
cp_ = np.where(hp_, cp_, 0)
topp = np.where(up, Xp, 0).max(0)
dc = np.array(np.where(has & (cap > 1e3))).T
da, dcap = a[dc[:, 0], dc[:, 1]], cap[dc[:, 0], dc[:, 1]]
order = np.argsort(dcap)
da, dcap = da[order], dcap[order]
fav = lambda Y: np.interp(Y, np.r_[0, LV], np.r_[0, np.array(avg)*1e-3])
rng = np.random.default_rng(1)
HOW = {'held constant (now)': lambda Y: f_own(Y, ap_, cp_),
       'held + average': lambda Y: f_own(Y, ap_, cp_) + np.where(Y > cp_, fav(Y) - fav(np.minimum(Y, cp_)), 0)}
res = {k: [] for k in HOW}
off = {k: [] for k in HOW}
for trial in range(200):
    lo = np.searchsorted(dcap, np.minimum(topp, dcap[-20]))
    d = lo + (rng.random(len(R))*(len(dcap) - lo)).astype(int)
    fd = lambda Y: f_own(Y, da[d], dcap[d])
    # the truth: its own term up to cap, then a donor's change beyond it
    ft = lambda Y: f_own(Y, ap_, cp_) + np.where(Y > cp_, fd(Y) - fd(np.minimum(Y, cp_)), 0)
    Qo = Xp*(1 + c_of(Xp) + ft(Xp))
    Xin = level(Qo*(1 - DEPTH), ft)
    for k, h in HOW.items():
        so, si = slopes(Xp*(1 + c_of(Xp) + h(Xp)), up), slopes(Xin*(1 + c_of(Xin) + h(Xin)), up)
        res[k].append([1e6*(1 - np.bincount(C, si, 512)[J].sum()/np.bincount(C, so, 512)[J].sum() - DEPTH)
                       for J in [(wl > lo_) & (wl < hi_) for lo_, hi_ in bands]])
        off[k].append(1e6*(1 - np.bincount(C, si, 512)/np.where(np.bincount(C, so, 512) > 0,
                                                                np.bincount(C, so, 512), np.nan) - DEPTH))
print('\n4. transit-depth error from what is not known beyond the trained levels, WASP-39 b (depth 21300 ppm), 200 draws')
print('   band: mean +- sd of the band, median over columns of the per-column sd [ppm]')
for k in HOW:
    v, o = np.array(res[k]), np.array(off[k])
    print('  ', k)
    for i, (lo_, hi_) in enumerate(bands):
        J = (wl > lo_) & (wl < hi_)
        cs = np.nanstd(o[:, J], 0)
        print(f'      {lo_}-{hi_}: {v[:, i].mean():+6.1f} +- {v[:, i].std():5.1f}   column {np.nanmedian(cs):6.1f}, '
              f'largest {np.nanmax(cs):6.0f}; columns above 50 ppm {(cs > 50).sum()} of {J.sum()}')
np.savez('runs/prism_multi/untrained/depth_errors.npz', wl=wl, held=np.array(off['held constant (now)']),
         average=np.array(off['held + average']))
