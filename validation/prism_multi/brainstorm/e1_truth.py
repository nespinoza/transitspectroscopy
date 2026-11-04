"""E1, second comparison: the same PRISM depths against SOSS at the PRISM resolution, with each
bin's real columns. Also the SOSS-free scatter: difference between the column sum and pipeline
spectra.
  python prism_multi/brainstorm/e1_truth.py      (from validation/)
"""

import sys, glob

import numpy as np

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import soss_fine as S

R = 'wasp39/results/'
RANGES = ((0.6, 2.06), (0.86, 2.06), (1.0, 1.7), (2.06, 2.8))


def stats(edges, depth, error, truth, label):
    wl = 0.5 * (edges[:-1] + edges[1:])
    out = []
    for lo, hi in RANGES:
        m = (wl > lo) & (wl < hi) & np.isfinite(depth) & np.isfinite(truth[:, 0])
        if m.sum() < 5:
            continue
        r = 1e6 * (depth[m] - truth[m, 0])
        c = r - np.polyval(np.polyfit(wl[m], r, 3), wl[m])
        e = 1e6 * np.hypot(error[m], truth[m, 1])
        out.append(
            f'{lo}-{hi}: mean {r.mean():5.0f} rms {r.std():4.0f} cubic {c.std():4.0f} exp '
            f'{np.median(e):3.0f} chi2 {np.sum(c**2 / e**2):4.0f}/{m.sum() - 4}'
        )
    print(f'{label:32s} ' + ' | '.join(out), flush=True)


ref = np.load('runs/prism_multi/brainstorm/e1_lamp_reset_lt53kDN.npz')
wl_cols, flux = ref['wl'], np.median(ref['flux'], axis=0)
edges = ref['edges']
pipe = np.load(R + 'prism_spectrum_trunccrds_best_ld.npz')
for fwhm in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0):
    t = S.truth_for_bins(edges, wl_cols, flux, fwhm)
    print(f'--- line profile FWHM {fwhm} pixels')
    # the pipeline bins have the same edges up to 5.32 um
    n = min(len(pipe['depth']), len(t))
    stats(pipe['edges'][: n + 1], pipe['depth'][:n], pipe['error'][:n], t[:n], 'pipeline cut')
    for name in (
        'lamp_reset_lt53kDN',
        'lamp_reset_lt50kDN',
        'lamp_reset_lt46kDN',
        'lamp_slopesonly_lt53kDN',
        '0024mean_reset_lt53kDN',
    ):
        d = np.load(f'runs/prism_multi/brainstorm/e1_{name}.npz')
        stats(d['edges'], d['depth'], d['error'], t, name)
