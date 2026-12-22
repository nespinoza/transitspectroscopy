"""Which columns make the package differ from version 4 at 1.68 um (and 0.93, 1.16, 1.38) on TRAPPIST-1 obs 53: each column's
light divided by the smooth light of its neighbours, package only, and the pixels of those columns."""
import glob

import numpy as np

import flag_pipeline_fit as P

V = 'trappist1_01981o053e04101'
D0 = 'runs/prism_multi/trappist1_chresp/'
D = P.load(V)
A, sel = P.ratio_design(V, D)
c = np.load(D0 + 'coverage.npz')
st = np.load(D0 + 'state_exposure.npz')
X, sat = st['median_ramp'], st['saturated']/st['integrations']
nb = len(D['t'])
F = {}
for var in ('chresp_box', 'chresprw_box', 'chresprw_opt'):
    zs = [np.load(f) for f in sorted(glob.glob(f'{D0}spec_{var}_seg00?_*.npz'))]
    s = np.concatenate([z['spectra'] for z in zs]).astype(float)
    full = np.full((len(s), 512), np.nan)
    full[:, zs[0]['x'].astype(int)] = s
    F[var] = np.nanmedian(full[:len(s)//20*20].reshape(-1, 20, 512), 1)[:nb]
wl, bc, F4 = D['wlb'], D['bc'], D['F']['zcal']
trace = zs[0]['trace']; xs = zs[0]['x'].astype(int)
for w0 in (.93, 1.16, 1.38, 1.68):
    j = int(np.nanargmin(abs(wl - w0)))
    print(f'\n{wl[j]:.3f} um, columns {bc[j]}, neighbouring bins good: {D["good"][j-3:j+4]}')
    for var, f in F.items():
        # columns against the summed light of nearby bins: a column's own departure in depth
        near = [i for i in range(j - 4, j + 5) if i != j and D['good'][i]]
        ref = np.nansum(np.stack([f[:, bc[i]].sum(-1) for i in near]), 0)
        q = [P.ratio_depth((f[:, k]/ref)[sel], A) for k in range(bc[j][0] - 2, bc[j][-1] + 3)]
        q4 = P.ratio_depth((F4[:, j]/np.nansum(F4[:, near], 1))[sel], A)
        print(f'  {var:13s} depth against neighbours per column ' + ' '.join(f'{a[0]:+5.0f}({a[1]*a[2]:3.0f})' for a in q)
              + f' | version 4, bin {q4[0]:+.0f} +- {q4[1]*q4[2]:.0f}')
    for k in bc[j]:
        r0 = int(round(trace[xs == k][0]))
        for r in range(r0 - 3, r0 + 4):
            print(f'    column {k} row {r:2d} code {c["code"][r, k]} trained {c["trained"][r, k]/1e3:5.1f} kDN  '
                  f'ramp {np.round(X[:, r, k]/1e3, 1)} saturated {np.round(sat[:, r, k], 2)}')
