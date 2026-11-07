"""Which pixels carry the column pattern of the factor, and how well could stars constrain per-pixel curves?
(1) Curvature of a column ramp is the sum of its rows' curvatures: second difference of the linearised sum,
split by distance from the brightest row, pattern between columns (about a 9-column median). Compared
between WASP-39 and WASP-6 (fixed in the detector?), both at their own charge. (2) Coverage: for each core
pixel, the charges reached in usable groups over all visits, and the error on a per-pixel departure at
40 kDN with one rate per visit. Statistical only. Run from validation/. Output: runs/prism_multi/pixel/.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/prism_multi/pixel')
L = C.own_curve('lamp')
lines = []


def log(s):
    lines.append(s)
    print(s, flush=True)


def med_ramp(name, directory):
    ramps, times, first, rows, cols, block = C.load_blocks(name, directory)
    k = first >= 1000
    m = np.median(ramps[k][:200], axis=0)
    return m, rows, cols


hp = lambda y: y - median_filter(y, 9, mode='nearest')
res = {}
for name, vis, d in (('WASP-39', 'wasp39_04101', 'runs/prism_multi/means'), ('WASP-6', 'wasp6_04101', 'runs/prism_multi')):
    m, rows, cols = med_ramp(vis, d)
    X = L(m)
    inc = np.diff(np.r_[np.zeros((1,) + X.shape[1:]), X], axis=0)
    dd = (inc[1] - inc[0])                     # curvature between groups 1 and 2 per pixel, DN
    ctr = 15
    rel = {o: dd[list(rows).index(ctr + o)] for o in (-3, -2, -1, 0, 1, 2, 3)}
    tot = dd[np.abs(rows - ctr) <= 5].sum(0)
    light = X[1][np.abs(rows - ctr) <= 5].sum(0)
    res[name] = dict(rel=rel, tot=tot, light=light, cols=cols, x1=m[0][list(rows).index(ctr)], x2=m[1][list(rows).index(ctr)])
    sel = (cols >= 89) & (cols < 121)
    log(f'{name}: columns 89-121, groups 1-2, curvature (second increment minus first), DN, about a 9-column median; total pattern sd {hp(tot)[sel].std():.0f} DN; as a fraction of the sum at group 2 {hp(tot/light)[sel].std()*100:.2f}%')
    for o, v in rel.items():
        h, t = hp(v)[sel], hp(tot)[sel]
        log(f'   row {ctr + o:2d}: median curvature {np.median(v[sel]):6.0f}, pattern sd {h.std():5.0f}, share of the total pattern variance (cov/var) {np.cov(h, t)[0, 1]/t.var():+.2f}, r with total {np.corrcoef(h, t)[0, 1]:+.2f}')
a, b = res['WASP-39'], res['WASP-6']
i = (a['cols'] >= 89) & (a['cols'] < 121)
log('same row, WASP-39 against WASP-6, pattern between columns, columns 89-121: r')
for o in a['rel']:
    log(f'   row {15 + o}: r {np.corrcoef(hp(a["rel"][o])[i], hp(b["rel"][o])[i])[0, 1]:+.2f}; sd {hp(a["rel"][o])[i].std():4.0f}, {hp(b["rel"][o])[i].std():4.0f} DN')
log(f'   total: r {np.corrcoef(hp(a["tot"])[i], hp(b["tot"])[i])[0, 1]:+.2f}')
# neighbour exchange: is the pattern a sum of opposing terms?
ro = {o: hp(a['rel'][o])[i] for o in (-1, 0, 1)}
log(f'WASP-39 core against neighbours: r(row 15, row 14) {np.corrcoef(ro[0], ro[-1])[0, 1]:+.2f}, r(row 15, row 16) {np.corrcoef(ro[0], ro[1])[0, 1]:+.2f}; sum of 14,15,16 pattern sd {(ro[0] + ro[-1] + ro[1]).std():.0f} DN; sum alone would be {np.sqrt(ro[0].var() + ro[-1].var() + ro[1].var()):.0f} if independent')
# pattern between columns of the group-1 charge of the brightest pixel against the curvature
x1 = hp(a['x1'])[i]
log(f'curvature total against the fine pattern of the brightest pixel at group 1: r {np.corrcoef(hp(a["tot"])[i], x1)[0, 1]:+.2f}; and at group 2: r {np.corrcoef(hp(a["tot"])[i], hp(a["x2"])[i])[0, 1]:+.2f}')
near = 53e3 - a['x2'][i]
log(f'how close the brightest pixel is to the limit at group 2 (kDN): median {np.median(near)/1e3:.1f}, 10-90% {np.percentile(near, 10)/1e3:.1f} {np.percentile(near, 90)/1e3:.1f}; r with total curvature {np.corrcoef(hp(a["tot"])[i], a["x2"][i] - np.median(a["x2"][i]))[0, 1]:+.2f}')
# 2. coverage
VIS = [(k, v, 'runs/prism_multi/means' if k in ('wasp39', 'trappist1a', 'trappist1b', 'trappist1c', 'trappist1d') else 'runs/prism_multi') for k, v in C.VISITS.items()]
samples = {}
names = []
for k, v, d in VIS:
    try:
        m, rows, cols = med_ramp(v, d)
    except Exception as ex:
        log(f'{k}: skipped ({str(ex)[:60]})')
        continue
    names.append(k)
    prof = np.median(m[0][:, (cols > 80) & (cols < 200)], axis=1)
    samples[k] = (m, rows, cols, int(rows[np.argmax(prof)]))
log(f'\ncoverage: {len(names)} visits; trace row per visit: ' + ', '.join(f'{k} {samples[k][3]}' for k in names))
SIG = 3.0
out = []
for rr in (14, 15, 16):
    for c in range(89, 121):
        xs, vis, tk = [], [], []
        for iv, k in enumerate(names):
            m, rows, cols, ctr = samples[k]
            if rr not in rows or c not in cols:
                continue
            ir, ic = list(rows).index(rr), list(cols).index(c)
            rs = np.abs(rows - ctr) <= 5
            pk = m[:, rs, max(ic - 1, 0):ic + 2].max(axis=(1, 2))
            for g in range(m.shape[0]):
                if pk[g] < 53e3:
                    xs.append(m[g, ir, ic]), vis.append(iv), tk.append(g + 1.)
        xs, vis, tk = np.array(xs), np.array(vis), np.array(tk)
        if len(xs) < 4:
            continue
        uv = np.unique(vis)
        u = xs/6e4
        A = np.zeros((len(xs), len(uv) + 2))
        for n_, iv in enumerate(uv):
            A[vis == iv, n_] = tk[vis == iv]
        A[:, -2] = 6e4*u**2
        A[:, -1] = 6e4*u**3
        try:
            cov = np.linalg.pinv(A.T @ A)*SIG**2
            J = np.zeros(A.shape[1])
            u40 = 4e4/6e4
            J[-2], J[-1] = 6e4*u40**2, 6e4*u40**3
            s40 = np.sqrt(J @ cov @ J)/4e4*100
        except Exception:
            s40 = np.nan
        hi = xs[xs > 3e4]
        out.append((rr, c, len(xs), len(uv), xs.max()/1e3, len(hi), len({int(x//5e3) for x in xs}), len(np.unique(vis[xs > 3e4])), s40))
o = np.array(out)
for rr in (14, 15, 16):
    q = o[o[:, 0] == rr]
    log(f'  row {rr}, cols 89-121, usable samples per pixel: median {np.median(q[:, 2]):.0f} from {np.median(q[:, 3]):.0f} visits; max charge {np.median(q[:, 4]):.1f} kDN; samples above 30 kDN {np.median(q[:, 5]):.0f} from {np.median(q[:, 7]):.0f} visits; 5 kDN bins filled {np.median(q[:, 6]):.0f} of 11; statistical error of a departure at 40 kDN: median {np.median(q[:, 8]):.2f}%, 90% {np.percentile(q[:, 8], 90):.2f}%')
(OUT/'decompose.txt').write_text('\n'.join(lines) + '\n')
np.save(OUT/'coverage.npy', o)
