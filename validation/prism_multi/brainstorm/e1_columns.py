"""E1 diagnosis: depth per column against SOSS at the PRISM resolution, and what the deviation goes
with: reads used, charge at the last read used, bad pixels in the column; independent halves of the
visit. Run from validation/.
"""

import sys, json

import numpy as np

sys.path.insert(0, 'prism_multi')
sys.path.insert(0, 'prism_multi/brainstorm')
import prism_colsum_lc as C
import soss_fine as S

B = 'runs/prism_multi/brainstorm/'
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
fine = np.load(S.OUT)['fine']
ramps, _, first, rows, cols, _ = C.load_blocks(C.VISITS['wasp39'])
mask = np.load('runs/prism_multi/ramps_wasp39_04101_00001-seg001.npz')['mask_dq']
med = np.median(ramps[first >= 1000], axis=0)
del ramps
for name in ('lamp_reset_lt53kDN', 'lamp_reset_lt46kDN'):
    d = np.load(f'{B}e1_{name}.npz')
    t, flux, wl, reads = d['times'], d['flux'], d['wl'], d['reads']
    orb = json.loads(str(d['orbit']))
    x = np.nonzero((wl > 0.75) & (wl < 2.0))[0]
    fm = np.median(flux, axis=0)
    rows_out = []
    half = len(t) // 2
    for j in x:
        c = wl[j]
        q1, q2 = (np.interp(c, wide['centres'][ok], wide[k][ok]) for k in ('q1', 'q2'))
        dep, err, _ = C.fit_bin(flux[:, j], t, orb, C.ORBITS['wasp39']['per'], q1, q2, 1)
        odd = C.fit_bin(flux[::2, j], t[::2], orb, C.ORBITS['wasp39']['per'], q1, q2, 1)[0]
        even = C.fit_bin(flux[1::2, j], t[1::2], orb, C.ORBITS['wasp39']['per'], q1, q2, 1)[0]
        e1 = C.fit_bin(flux[:half, j], t[:half], orb, C.ORBITS['wasp39']['per'], q1, q2, 1)[0]
        e2 = C.fit_bin(flux[half:, j], t[half:], orb, C.ORBITS['wasp39']['per'], q1, q2, 1)[0]
        weight = np.zeros(len(wl))
        weight[j] = 1.0
        tr = S.truth_for_bins(np.array([c - 1e-3, c + 1e-3]), wl, weight, 2.0, fine)[0, 0]
        k = max(int(reads[j]) - 1, 0)
        rsel = np.abs(rows - 15) <= 5
        rows_out.append(
            (
                cols[j],
                c,
                dep,
                err,
                tr,
                reads[j],
                med[k, rsel, j].max(),
                odd,
                even,
                e1,
                e2,
                (mask[rsel, j] != 0).sum(),
            )
        )
    r = np.array(rows_out)
    np.save(f'{B}e1_columns_{name}.npy', r)
    res = 1e6 * (r[:, 2] - r[:, 4])
    res = res - np.polyval(np.polyfit(r[:, 1], res, 3), r[:, 1])
    oe = 1e6 * (r[:, 7] - r[:, 8]) / 2
    hh = 1e6 * (r[:, 9] - r[:, 10]) / 2
    print(
        f'== {name}: {len(r)} columns; per-column about a cubic rms {res.std():.0f}, formal error '
        f'median {1e6 * np.median(r[:, 3]):.0f}; odd-even blocks/2 rms {oe.std():.0f}; '
            f'first-second half of the visit/2 rms {hh.std():.0f}'
    )
    for rd in np.unique(r[:, 5]):
        m = r[:, 5] == rd
        print(
            f'  reads {int(rd)}: n {m.sum():3d}, rms {res[m].std():5.0f}, mean '
                f'{res[m].mean():5.0f}, formal {1e6 * np.median(r[m, 3]):4.0f}'
        )
    for lo, hi in ((0, 30e3), (30e3, 40e3), (40e3, 46e3), (46e3, 50e3), (50e3, 53e3)):
        m = (r[:, 6] >= lo) & (r[:, 6] < hi)
        if m.sum() > 2:
            print(
                f'  charge at last read used {lo / 1e3:.0f}-{hi / 1e3:.0f} kDN: n '
                    f'{m.sum():3d}, rms {res[m].std():5.0f}, mean {res[m].mean():5.0f}'
            )
    bad = r[:, 11] > 0
    print(
        f'  columns with flagged pixels in the aperture: n {bad.sum()}, rms '
            f'{res[bad].std():.0f}; without: n {(~bad).sum()}, rms {res[~bad].std():.0f}'
    )
    big = np.argsort(-np.abs(res))[:14]
    print(
        '  largest:',
        [
            (
                int(r[i, 0]),
                round(float(r[i, 1]), 3),
                int(res[i]),
                int(r[i, 5]),
                int(r[i, 6] / 1e3),
                int(r[i, 11]),
            )
            for i in big
        ],
    )
