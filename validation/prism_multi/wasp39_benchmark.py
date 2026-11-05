"""Is our PRISM spectrum low at 2.8-4 um? Mean depth per band of this work, the four Rustamkulov et al.
(2023) reductions and the Carter et al. (2024) uniform spectra (PRISM, SOSS, G395H, NIRCam; free and
fixed limb darkening). Carter et al. fix the same orbit used here. Run from validation/ with the folder
holding the Zenodo files as argument. Output: runs/wasp39/juliet/benchmark.txt.
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

base = Path(sys.argv[1])
z = np.load('runs/wasp39/juliet/spectra.npz', allow_pickle=True)
P, S = z['prism'], z['soss']
BANDS = ((0.86, 1.0), (1.0, 1.32), (1.32, 1.64), (1.64, 2.06), (2.06, 2.5), (2.5, 2.8), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.3))


def read_b(ld, mode):
    f = base/'bm'/f'{ld}__{mode}__R100.csv'
    if not f.exists():
        f = base/'bm'/f'{ld}__{mode}__bins_scale5.csv'
    if not f.exists():
        return None
    r = list(csv.DictReader(open(f)))
    w = np.array([float(x['wave']) for x in r])
    p = np.array([float(x['rp/rs']) for x in r])
    e = np.array([0.5*(float(x['rp/rs_err_low']) + float(x['rp/rs_err_hih'])) for x in r])
    return w, 1e6*p**2, 1e6*2*p*e


SP = {'this work PRISM (juliet)': (P[:, 0], P[:, 1], P[:, 3]), 'this work SOSS (juliet)': (S[S[:, 0] < 2.8, 0], S[S[:, 0] < 2.8, 1], S[S[:, 0] < 2.8, 3])}
for n in ('Eureka', 'FIREFLy', 'Tiberius', 'Tshirt'):
    with h5py.File(base/f'x/transit_spectra/{n}_transit_spec.h5', 'r') as f:
        SP[f'Rustamkulov {n}'] = (f['wavelength'][()], 1e6*f['transit_depth'][()], 1e6*f['transit_depth_uncertainty'][()])
for ld, tag in (('Fit_LimbDarkening', 'fit LD'), ('Fixed_LimbDarkening', 'fixed LD')):
    for mode in ('NIRSpec_PRISM', 'NIRISS_SOSS_Order1', 'NIRISS_SOSS_Order2', 'NIRSpec_G395H_NRS1', 'NIRSpec_G395H_NRS2', 'NIRCam_F322W2'):
        x = read_b(ld, mode)
        if x is not None:
            SP[f'Carter {mode.replace("NIRSpec_", "").replace("NIRISS_", "")} {tag}'] = x


def band(sp, lo, hi):
    m = (sp[0] >= lo) & (sp[0] < hi) & np.isfinite(sp[1])
    if m.sum() < 2:
        return np.nan
    w = 1/sp[2][m]**2
    return (sp[1][m]*w).sum()/w.sum()


lines = ['Weighted mean depth in each band, minus this work PRISM (ppm)']
lines.append(f'{"":34s}' + ' '.join(f'{a:.2f}-{b:.2f}' for a, b in BANDS))
ours = [band(SP['this work PRISM (juliet)'], *b) for b in BANDS]
lines.append(f'{"this work PRISM, absolute":34s}' + ' '.join(f'{x:9.0f}' for x in ours))
for k, sp in SP.items():
    if k.startswith('this work PRISM'):
        continue
    lines.append(f'{k:34s}' + ' '.join(('        .' if not np.isfinite(band(sp, *b)) else f'{band(sp, *b) - o:+9.0f}') for b, o in zip(BANDS, ours)))
txt = '\n'.join(lines)
print(txt)
Path('runs/wasp39/juliet/benchmark.txt').write_text(txt + '\n')
