"""One-group ramps: is the first read, corrected, good enough for a transit depth, and should the charge that moved
before it be removed too? WASP-39 b's first read alone (as if NGROUPS = 1), median ramps in and out of transit saved by
the state pass (chunks of ~1780 integrations). Depth per band from the first read: raw level, pixel curve only (what a
linearity step can do), pixel curve minus the charge moved from 0 to the first read (light = the read itself); against
the depth of the first valid group differences (corrected). From validation/, PYTHONPATH=prism_multi."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tests'))
import _support  # noqa: E402,F401
from transitspectroscopy.core import charge_response as CR  # noqa: E402

m = CR.ChargeResponse.load('runs/prism_multi/ref/prism_nrs1_sub512_charge_response.fits')
D = 'runs/wasp39/prism_chresp/'
L = lambda s: [np.asarray(np.load(D + f)['median_ramp'], float) for f in s]
fs = {k: sorted(p.name for p in Path(D + k).glob('chrespstate_*.npz')) for k in ('seg002', 'seg003', 'seg004')}
Xo = [L([f'seg002/{fs["seg002"][0]}'])[0], np.mean(L([f'seg004/{f}' for f in fs['seg004']]), 0)]
Xi = np.mean(L([f'seg003/{f}' for f in fs['seg003'][:2]]), 0)
# out of transit at the time of the transit chunks (linear between the two sides)
tm = (12583 - 6300)/(18800 - 6300)
Xo = Xo[0]*(1 - tm) + Xo[1]*tm
st = m.prepare(np.asarray(np.load(D + 'state_exposure.npz')['median_ramp'], float), origin=(958, 1024))
b = np.load(D + 'spec_chresp_box_seg002_00000.npz')
x, w, t = b['x'].astype(int), b['wavelengths'], b['trace']
ap = np.zeros((32, 512), bool)
ap[:, x] = abs(np.arange(32)[:, None] - t) < 10.5
wl = np.full(512, np.nan)
wl[x] = w
rs, cs = st.crop


def moved_first(X0):
    """charge moved into each pixel from the reset to the first read"""
    Xf = X0[rs, cs]
    Y = np.stack([np.zeros_like(Xf), Xf])
    F = np.maximum(Xf, 0)
    I = CR.boundary_light(F, st.valid_light, st.shapes, m.read_noise)
    n = [k for k, v in m.flows.items() if v]
    T = CR.term_arrays(n, Y, F, I, m.ceiling, m.scale, m.onset, m.onset_width)
    out = np.zeros_like(X0)
    out[rs, cs] = np.nan_to_num(sum(m.flows[k]*T[k][0] for k in n))
    return out


Q = lambda X: m.linearize(X, (958, 1024))
lev = {'raw level': (Xo[0], Xi[0]), 'curve only': (Q(Xo)[0], Q(Xi)[0]),
       'curve - moved': (Q(Xo)[0] - moved_first(Xo[0]), Q(Xi)[0] - moved_first(Xi[0]))}
G = lambda X: np.diff(m.correct(X, st), axis=0)[0]
lev['first difference, corrected'] = (G(Xo), G(Xi))
mv = moved_first(Xo[0])
print(f'charge moved before the first read: largest {mv.max():+.0f} / {mv.min():+.0f} DN; sum over a column (ppm of its '
      f'light, largest) {1e6*np.nanmax(abs(mv.sum(0)[x])/Xo[0].sum(0)[x]):.1f}')
okp = ap & np.isfinite(Xo).all(0) & np.isfinite(Xi).all(0)
okp &= st_ok if (st_ok := np.pad(st.valid[0], ((4, 4), (0, 0)))) is not None else True
print('depth (ppm), sum over the aperture, pixels whose first group difference is valid; and brightest pixel per column')
bands = ((.6, .9), (.9, 1.3), (1.3, 2.), (2., 2.7), (2.7, 3.5), (3.5, 4.2))
for k, (o, i) in lev.items():
    o, i = np.where(okp, o, 0), np.where(okp, i, 0)
    core = Xo[0]*okp
    pk = core.argmax(0)
    s = []
    for lo, hi in bands:
        J = np.where((wl > lo) & (wl < hi))[0]
        s.append(f'{1e6*(1 - i[:, J].sum()/o[:, J].sum()):7.0f} |{1e6*(1 - i[pk[J], J].sum()/o[pk[J], J].sum()):6.0f}')
    print(f'  {k:28s}' + '  '.join(s))
