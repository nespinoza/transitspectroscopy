"""Outlier-robust version of the shared-law fit: fit, drop outlier pixels, refit, until no pixel changes.

A pixel is the unit (its whitened group differences are correlated). Its score is the RMS of its whitened residuals,
r_p = sqrt(chi2_p / n_p). Model errors scale with the light, so r_p grows with F; a pooled cut would remove exactly the
bright near-fill pixels; and the model misfit grows towards fill (a first version binned only in light and dropped
51 % of the pixels reaching 45-60 kDN). r_p is therefore compared with pixels of similar light AND similar level
reached at the last group: training pixels are binned in log F (6 quantile bins) x level (0-20, 20-30, 30-38, 38-45,
>45 kDN), and in each bin centre = median, scale = 1.4826 MAD; a pixel is an outlier when r_p > centre + K scale. The same thresholds (from the training pixels) are applied to held-out visits.

Test (50 kDN ceiling, filled validity, direction_test columns): DQ_FIX on/off x clipping on/off, models M0 (current)
and M2 (+ row + column drift); train = all non-held visits without WASP-103; scores as direction_test.py.
  PRISM_ARCHIVE=1 python prism_multi/robust_fit.py [nodq]     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/robust_fit[_nodq].txt; per-visit designs cached in runs/prism_multi/diff/robust/
"""
import re
import sys
from pathlib import Path

import numpy as np

import direction_test as DT
import fill_onset as FO
import flow_law as FL
import joint_depletion as JD
import joint_shared_law as SL

K = 10.0
NBIN = 6
LEV = np.array([-np.inf, 20e3, 30e3, 38e3, 45e3, np.inf])
MAXIT = 8
KEEP_IN_MEMORY = False


def cache_dir(tag):
    d = Path('runs/prism_multi/diff/robust')/tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def build(vf, tag):
    d = cache_dir(tag)
    for i, v in enumerate(sorted(vf)):
        f = d/f'{v}.npz'
        if f.exists() and 'L' in np.load(f).files:
            continue
        P = JD.prepare(v, vf)
        if f.exists():                                           # older cache without the level: add it
            z = dict(np.load(f))
            z['L'] = P['X'][-1].ravel().astype(np.float32)
            np.savez(f, **z)
            continue
        dX, cols = FO.raw_columns(P)
        D = SL.whiten_ids(P, dX, cols + DT.drift_columns(P['X'], P['F']))
        np.savez(f, y=D['y'].astype(np.float32), A=D['A'].astype(np.float32), pid=D['pid'].astype(np.int32),
                 F=P['F'].ravel().astype(np.float32), L=P['X'][-1].ravel().astype(np.float32))
        if i % 10 == 0:
            print(f'  built {i + 1}/{len(vf)} {v}', flush=True)


_MEM = {}


def load(tag, v):
    if (tag, v) in _MEM:
        return _MEM[(tag, v)]
    z = np.load(cache_dir(tag)/f'{v}.npz')
    if KEEP_IN_MEMORY:
        _MEM[(tag, v)] = (z['y'].astype(float), z['A'].astype(float), z['pid'], np.stack([z['F'], z['L']]))
        return _MEM[(tag, v)]
    return z['y'].astype(float), z['A'].astype(float), z['pid'], np.stack([z['F'], z['L']])


def pixel_scores(y, A, pid, F, th):
    r2 = (y - A @ th)**2
    u, inv = np.unique(pid, return_inverse=True)
    c2 = np.bincount(inv, r2)
    n = np.bincount(inv)
    return u, inv, np.sqrt(c2/n), F[:, u]


class Thresholds:
    def __init__(self, rs, FL_, k=None):
        k = K if k is None else k
        lf = np.log10(np.maximum(FL_[0], 1))
        self.edges = np.quantile(lf, np.linspace(0, 1, NBIN + 1))
        self.edges[0], self.edges[-1] = -np.inf, np.inf
        b = self.bins(FL_)
        self.cut = np.full(NBIN*(len(LEV) - 1), np.inf)
        for j in range(self.cut.size):
            x = rs[b == j]
            if len(x) >= 30:
                self.cut[j] = np.median(x) + k*1.4826*np.median(np.abs(x - np.median(x)))

    def bins(self, FL_):
        bf = np.clip(np.searchsorted(self.edges, np.log10(np.maximum(FL_[0], 1))) - 1, 0, NBIN - 1)
        bl = np.clip(np.searchsorted(LEV, FL_[1]) - 1, 0, len(LEV) - 2)
        return bl*NBIN + bf

    def bad(self, r, FL_):
        return r > self.cut[self.bins(FL_)]


def gram(y, A, keep_rows):
    B = np.column_stack([y[keep_rows], A[keep_rows]])
    return B.T @ B, int(keep_rows.sum())


def fit(tag, train, T, clip, k=None, drop0=None, maxit=MAXIT, tol=5, out=None):
    """Iterate fit -> drop pixels > k robust sigma above pixels of similar light and level -> refit, until at most
    tol pixels change (or maxit). Returns theta, thresholds (or None), fraction dropped, iterations; the final drop
    lists are put in out['drop'] when out is a dict (to continue at a lower k)."""
    drop = dict(drop0) if drop0 else {v: np.zeros(0, int) for v in train}
    th, thr, frac, it = None, None, 0.0, 0
    for it in range(maxit if clip else 1):  # noqa: B007
        G = 0
        for v in train:
            y, A, pid, _ = load(tag, v)
            G = G + gram(y, A, ~np.isin(pid, drop[v]))[0]
        th = T @ SL.fitG(G, T, np.zeros(T.shape[0]))[0]
        if not clip:
            break
        sc = {v: pixel_scores(*load(tag, v)[:3], load(tag, v)[3], th) for v in train}
        thr = Thresholds(np.concatenate([s[2] for s in sc.values()]), np.concatenate([s[3] for s in sc.values()], 1), k)
        new = {v: s[0][thr.bad(s[2], s[3])] for v, s in sc.items()}
        npx = sum(len(s[0]) for s in sc.values())
        frac = sum(len(x) for x in new.values())/npx
        changed = sum(len(np.setxor1d(new[v], drop[v])) for v in train)
        print(f'    iteration {it + 1}: {frac*100:.2f} % of {npx} training pixels dropped, {changed} changed', flush=True)
        drop = new
        if changed <= tol:
            break
    if out is not None:
        out['drop'] = drop
    return th, thr, frac, it + 1


def score(tag, vs, th, thr):
    c2 = n = c2c = nc = 0
    nd = npx = 0
    for v in vs:
        y, A, pid, F = load(tag, v)
        r2 = (y - A @ th)**2
        c2 += r2.sum()
        n += len(y)
        if thr is not None:
            u, inv, r, Fu = pixel_scores(y, A, pid, F, th)
            keep = ~thr.bad(r, Fu)[inv]
            c2c += r2[keep].sum()
            nc += keep.sum()
            nd += (~thr.bad(r, Fu)).size - (~thr.bad(r, Fu)).sum()
            npx += len(u)
    return c2/max(n, 1), (c2c/max(nc, 1) if thr is not None else np.nan), (nd/max(npx, 1) if thr is not None else 0)


def main():
    nodq = 'nodq' in sys.argv
    FL.DQ_FIX = not nodq
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    tag = 'nodq' if nodq else FL.BAD
    vf = FL.visit_files()
    build(vf, tag)
    new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                         # noqa: E731
    held = [v for v in vf if v.startswith(JD.HELD)]
    W103 = [v for v in vf if v.startswith('wasp103')]
    TOI = [v for v in vf if v.startswith('toi4010')]
    train = [v for v in vf if v not in held and v not in W103]
    SCS = {'H1': [v for v in held if not new(v)], 'H2': [v for v in held if new(v)], 'WASP-103': W103,
           'TOI-4010': TOI, 'WASP-19 b': ['wasp19b']}
    M0 = SL.C_CUR[:4] + FO.FLOW + FO.C_OR + FO.C_OC
    MODELS = {'M0 current': M0, 'M2 + row + col drift': M0 + DT.D_ROW + DT.D_COL}
    lines = [f'DQ_FIX {FL.DQ_FIX}; {len(train)} training visits; K = {K}; each score: all pixels / outlier pixels '
             f'removed (% pixels removed)']
    for mname, cols in MODELS.items():
        T = SL.T_of(DT.NP, cols)
        for clip in (False, True):
            print(f'{mname} clip={clip}', flush=True)
            th, thr, frac, nit = fit(tag, train, T, clip)
            s = []
            for k, vs in SCS.items():
                a, b, d = score(tag, vs, th, thr)
                s.append(f'{k} {a:.5f}' + (f' / {b:.5f} ({d*100:.1f}%)' if clip else ''))
            lines.append(f'{mname:22s} {"clipped" if clip else "plain":8s}'
                         + (f'[{frac*100:.2f}% train pixels dropped, {nit} it] ' if clip else '') + ' | '.join(s))
            print(lines[-1], flush=True)
    Path(f'runs/prism_multi/diff/robust_fit_{tag}.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
