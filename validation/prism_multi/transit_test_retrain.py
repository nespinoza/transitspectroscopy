"""Transit test of the retrained curves (retrain_defaults.py) at every ceiling: do the group differences agree on the depth?

Same test as transit_test_pixel.py: per block (20 integrations), linearised group differences summed over 3-column
boxes (rows 4-27: charge moving between rows cancels inside a box, so only the response curve matters); each group
difference's light curve fitted with a + b t + D_k s(t); a correct response gives equal D_k.
Responses: 'previous' = fill_onset_filled 50 kDN curve (the reference of the earlier transit tests); 'new <c>' = the
retrained curve for ceiling c (drift model, pixel screen, 10 sigma clip, WASP-103 in, WD 1856 out).
Visits (all held out of every fit): H1 = TRAPPIST-1 1331 o001-o003, o104, 9256 o013, and WASP-39 (reported apart);
H2 = the 5 held-out archive TRAPPIST-1 visits. Visits are pooled only with others of the same group count.
Box classes: (a) peak below 38 kDN at the last read, by peak 0-10 / 10-38 kDN, all group differences; (b) filling
boxes (peak > 38 kDN at the last read), group differences ending below 45 / 50 / 55 kDN, by how many are kept.
  PRISM_ARCHIVE=1 python prism_multi/transit_test_retrain.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/transit_test_retrain.{txt,npz}
"""
import json

import numpy as np

import flow_law as FL
import joint_depletion as JD
import transit_test_bestmodel as TB
import transit_test_nearfill as TN

OUT = TB.OUT
Z = np.load(OUT/'retrain_defaults.npz')
RESP = {'previous': np.load(OUT/'fill_onset_filled.npz')['50000|+ onset rows + cols|train'][:6]}
for k in sorted(Z.files, key=lambda s: float(s.split('|')[0])):
    RESP[f'new {float(k.split("|")[0])/1e3:.0f}'] = Z[k][:6]
_NW = OUT/'retrain_noW103.npz'
if _NW.exists():                                                      # retrain_noW103.py: WASP-103 out of training
    RESP['new 50 noW103'] = np.load(_NW)['50000|M2 clip|train no WASP-103'][:6]
NAMES = list(RESP)
CEIL = [45e3, 50e3, 55e3]
CLS = [(0, 10e3), (10e3, 38e3)]
H2 = ['trappist1_01201o112e04101', 'trappist1_01981o053e04101', 'trappist1_02589o007e04101',
      'trappist1_06456o003e04101', 'trappist1_09256o010e04101']
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def box_series(v, vf):
    Xmed, _ = FL.levels(v, vf)
    bad = TB.bad_mask(Xmed)
    lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500))
    colmax = Xmed.max(1)
    nbmax = np.maximum(np.maximum(colmax, np.roll(colmax, 1, -1)), np.roll(colmax, -1, -1))
    bmax = nbmax[:, bc].max(-1)
    L = {n: [] for n in NAMES}
    tt = []
    for i, f in enumerate(vf[v]):
        z = np.load(f)
        h = json.loads(str(z['header']))
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        sl = slice(int(np.ceil(FL.SKIP_S/(float(h['TGROUP'])*(int(h['NGROUPS']) + 1)*int(z['block'])))), None) \
            if i == 0 else slice(None)
        R = R[sl]
        X = TB.fix(R - R[:, :1] + (R[:, 1:2] - R[:, :1]), bad[None, None])
        del R
        for n in NAMES:
            L[n].append(np.diff((X*(1 + TB.curve(RESP[n], X))).sum(2)[..., bc].sum(-1), axis=1))
        tt.append(z['mid_time'][sl])
        del X
    t = (np.concatenate(tt) - np.concatenate(tt)[0])*24
    return t, {n: np.concatenate(L[n]) for n in NAMES}, bmax


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375', 'wd1856534')
    vf = FL.visit_files()
    visits = [v for v in vf if v.startswith(JD.HELD) and v != 'wasp19b']
    res, ngd = {}, {}
    for v in visits:
        t, L, bmax = box_series(v, vf)
        ng = bmax.shape[0]
        ngd[v] = ng - 1
        pre = bmax[-1] < 38e3
        intr = TB.transit_flags(t, L['previous'][..., pre].sum((1, 2)))
        log(f'{v}: {ng} groups, {len(t)} blocks, in transit {intr.sum()}; boxes below 38 kDN {pre.sum()}, '
            f'filling {(~pre).sum()}')
        for a, b in CLS:
            m = pre & (bmax[-1] >= a) & (bmax[-1] < b)
            if m.sum() == 0:
                continue
            for name in NAMES:
                D, E, Dm = TN.depths(t, intr, L[name][..., m].sum(-1))
                res[(v, f'peak {a/1e3:.0f}-{b/1e3:.0f} kDN', name)] = (D - Dm, E, Dm, m.sum())
        for lm in CEIL:
            nk = np.cumprod(bmax[1:] < lm, axis=0).sum(0)
            for n in range(2, ng):
                m = ~pre & (nk == n)
                if m.sum() == 0:
                    continue
                for name in NAMES:
                    D, E, Dm = TN.depths(t, intr, L[name][:, :n][..., m].sum(-1))
                    res[(v, f'fill, ceiling {lm/1e3:.0f}, keep {n}', name)] = (D - Dm, E, Dm, m.sum())
    groups = {'H1 TRAPPIST-1': [v for v in visits if v.startswith('trappist1') and v not in H2], 'WASP-39': ['wasp39']}
    for v in H2:
        if v in ngd:
            groups.setdefault(f'H2 TRAPPIST-1, {ngd[v] + 1} groups', []).append(v)
    log('\n=== D_k - mean depth (ppm), pooled per group of visits; chi2 about equal depths (dof) ===')
    out = {}
    classes = sorted({k[1] for k in res}, key=lambda s: (s.startswith('fill'), s))
    for cl in classes:
        log(f'\n-- {cl}')
        for gname, vs in groups.items():
            for name in NAMES:
                keys = [(v, cl, name) for v in vs if (v, cl, name) in res]
                if not keys:
                    continue
                dd = np.array([res[k][0] for k in keys])
                ee = np.array([res[k][1] for k in keys])
                mu = (dd/ee**2).sum(0)/(1/ee**2).sum(0)
                se = 1/np.sqrt((1/ee**2).sum(0))
                chi = ((dd/ee)**2).sum()
                dof = dd.size - len(keys)
                nb = sum(res[k][3] for k in keys)
                depth = np.mean([res[k][2] for k in keys])
                log(f'  {gname:26s} {name:13s} ({nb:3d} box-visits, depth {depth*1e6:5.0f}) '
                    + ' '.join(f'{x*1e6:+5.0f}+-{s*1e6:2.0f}' for x, s in zip(mu, se)) + f'  chi2 {chi:6.1f}/{dof}')
                out[f'{cl}|{gname}|{name}'] = np.r_[mu, se, chi, dof, depth]
    (OUT/'transit_test_retrain.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'transit_test_retrain.npz', **out)


if __name__ == '__main__':
    main()
