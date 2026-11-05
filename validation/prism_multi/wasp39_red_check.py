"""Why is the current PRISM estimator low at 3.2-3.6 um against other JWST spectra? Least-squares depths
per band for existing variants (curve, aperture, reads) and the plain charge profile across the slit.
Run from validation/ with the folder of published spectra as argument.
"""
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

base = Path(sys.argv[1])
B = 'runs/prism_multi/brainstorm/'
BANDS = ((1.64, 2.06), (2.06, 2.5), (2.5, 2.8), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.3))
lit = []
for n in ('Eureka', 'FIREFLy', 'Tiberius', 'Tshirt'):
    with h5py.File(base/f'x/transit_spectra/{n}_transit_spec.h5', 'r') as f:
        lit.append((f['wavelength'][()], 1e6*f['transit_depth'][()], 1e6*f['transit_depth_uncertainty'][()]))


def wm(c, d, e, lo, hi):
    m = (c >= lo) & (c < hi) & np.isfinite(d) & np.isfinite(e)
    return (d[m]/e[m]**2).sum()/(1/e[m]**2).sum()


L = [np.mean([wm(*x, *b) for x in lit]) for b in BANDS]
print('minus the mean of the four Rustamkulov reductions (ppm); raw depths, no slope factor')
print(f'{"":30s}' + ' '.join(f'{a:.2f}-{b:.2f}' for a, b in BANDS))
for lab, f in (('lamp curve, rows +-5, <53', 'e1_lamp_reset_lt53kDN'), ('0024 curve, rows +-5, <53', 'e1_0024mean_reset_lt53kDN'),
               ('lamp, rows +-3', 'e1_lamp_reset_lt53kDN_rowspm3'), ('lamp, rows +-4', 'e1_lamp_reset_lt53kDN_rowspm4'),
               ('lamp, rows +-7', 'e1_lamp_reset_lt53kDN_rowspm7'), ('lamp, slopes only', 'e1_lamp_slopesonly_lt53kDN'),
               ('lamp, quadratic baseline', 'e1_lamp_reset_lt53kDN_quadraticbaseline')):
    r = np.load(B + f + '.npz', allow_pickle=True)
    print(f'{lab:30s}' + ' '.join(f'{wm(r["centres"], 1e6*r["depth"], 1e6*r["error"], *b) - l:+9.0f}' for b, l in zip(BANDS, L)), flush=True)
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
med = np.median(ramps[first >= 1000], axis=0)
del ramps
rate = (med[-1] - med[0])/(med.shape[0] - 1)
wl = C.wavelengths(cols)
print('\nrate per group across the slit, by row, band mean (DN/group), and share of the rows +-5 sum')
print('row  ' + ' '.join(f'{r:6d}' for r in rows))
for lo, hi in ((1.64, 2.06), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.3)):
    m = (wl >= lo) & (wl < hi)
    prof = np.median(rate[:, m], axis=1)
    print(f'{lo:.2f}-{hi:.2f} ' + ' '.join(f'{x:6.1f}' for x in prof) + f'   rows +-5 sum {prof[np.abs(rows - 15) <= 5].sum():.0f}; peak charge at last read {np.median(med[-1][:, m].max(0)):.0f}')

print('\nwith the slope factor, linear baseline, minus the four Rustamkulov reductions')
print(f'{"":30s}' + ' '.join(f'{a:.2f}-{b:.2f}' for a, b in BANDS))
out = {}
for lab, kw in (('lamp curve', {}), ('0024 curve', dict(curve='0024'))):
    r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True, **kw)
    c, d, e, k = r['centres'], 1e6*r['depth'], 1e6*r['error'], r['kappa']
    print(f'{lab + " raw":30s}' + ' '.join(f'{wm(c, d, e, *b) - l:+9.0f}' for b, l in zip(BANDS, L)))
    print(f'{lab + " / factor":30s}' + ' '.join(f'{wm(c, d/k, e, *b) - l:+9.0f}' for b, l in zip(BANDS, L)))
    print(f'{lab + " factor":30s}' + ' '.join(f'{np.nanmedian(k[(c >= a) & (c < b)]):9.4f}' for a, b in BANDS), flush=True)
    out[lab] = d/k
g = np.isfinite(out['lamp curve']) & np.isfinite(out['0024 curve']) & (c > 0.86) & (c < 4.3)
print(f'lamp minus 0024 per bin after the factor: mean {np.mean(out["lamp curve"][g] - out["0024 curve"][g]):+.0f}, rms {np.std(out["lamp curve"][g] - out["0024 curve"][g]):.0f} ppm')
