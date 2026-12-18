"""Which archive visits help the near-fill model? Fit the curve + charge movement (+ spill onset) at the 50 kDN
ceiling (filled validity) on several training sets and score each on the same held-out sets:
  H1  the original validation visits: TRAPPIST-1 1331 o001-o003, o104, 9256 o013, WASP-39
  H2  5 archive TRAPPIST-1 visits held out (joint_depletion.HELD; one per program, 2022-2025)
Training sets: A old 17 non-TRAPPIST visits; B all non-TRAPPIST visits (old + archive); C B without long ramps
(> 12 groups); D A + the other 17 archive TRAPPIST-1 visits; E B + those 17 (everything); F those 17 only.
WASP-103 and VHS 1256 b are excluded upstream (flow_law.ARCH_EXCLUDE).
  PRISM_ARCHIVE=1 python prism_multi/archive_splits.py [ceiling_kDN]   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/archive_splits_<ceiling>.txt
"""
import json
import re
import sys

import numpy as np

import flow_law as FL
import fill_onset as FO
import joint_depletion as JD
import joint_shared_law as SL

LF = float(sys.argv[1])*1e3 if len(sys.argv) > 1 else 50e3
FL.validity = FO.validity_filled
FL.LFILL = LF
vf = FL.visit_files()
new = lambda v: bool(re.search(r'_\d{5}o\d{3}e', v))                       # noqa: E731
ng = {v: int(json.loads(str(np.load(vf[v][0], allow_pickle=True)['header']))['NGROUPS']) for v in vf}
H1 = [v for v in vf if v.startswith(JD.HELD) and not new(v)]
H2 = [v for v in vf if v.startswith(JD.HELD) and new(v)]                    # 5 held-out archive TRAPPIST-1 visits
T1 = [v for v in vf if v.startswith('trappist1') and new(v) and v not in H2]  # 17 archive TRAPPIST-1 visits that train
other = [v for v in vf if not v.startswith(JD.HELD) and v not in T1]
A = [v for v in other if not new(v)]
B = other
C = [v for v in B if ng[v] <= 12]
SETS = {'A old 17': A, 'B all non-TRAPPIST': B, 'C B, <= 12 groups': C, 'D A + 17 TRAPPIST-1': A + T1,
        'E B + 17 TRAPPIST-1 (all)': B + T1, 'F 17 TRAPPIST-1 only': T1}
CACHE = FL.Path('runs/prism_multi/diff')/f'archive_splits_G_{LF/1e3:.0f}.npz'
cache = dict(np.load(CACHE)) if CACHE.exists() else {}
data = {}
for v in sorted(set(sum(SETS.values(), [])) | set(H1) | set(H2)):
    if f'G|{v}' not in cache:
        D = FO.design(JD.prepare(v, vf))
        cache[f'G|{v}'], cache[f'n|{v}'] = D['G'], np.array(D['n'])
        del D
    data[v] = (cache[f'G|{v}'], int(cache[f'n|{v}']))
np.savez(CACHE, **cache)
cur = SL.C_CUR[:4]
MODELS = {'curve + flow': cur + FO.FLOW, '+ onset rows': cur + FO.FLOW + FO.C_OR,
          '+ onset rows + cols': cur + FO.FLOW + FO.C_OR + FO.C_OC}
g = lambda vs: (sum(data[v][0] for v in vs), sum(data[v][1] for v in vs))  # noqa: E731
G1, n1 = g(H1)
G2, n2 = g(H2)
per = {v: data[v] for v in H1}
lines = [f'ceiling {LF/1e3:.0f} kDN; H1 = {H1} ({n1} group differences); H2 = {H2} ({n2})']
for mname, cols in MODELS.items():
    lines.append(f'\n== {mname}')
    T = SL.T_of(FO.NP, cols)
    for sname, vs in SETS.items():
        Gt, nt = g(vs)
        q, c2 = SL.fitG(Gt, T, np.zeros(FO.NP))
        th = T @ q
        s2 = f'{SL.chiG(G2, n2, th):8.5f}'
        pv = ' '.join(f'{SL.chiG(*per[v], th):.5f}' for v in H1)
        lines.append(f'{sname:24s} visits {len(vs):3d} n {nt:8d}  train {c2/nt:8.5f}  H1 {SL.chiG(G1, n1, th):8.5f}  '
                     f'H2 {s2}   curve % 38/45/50 ' + ' '.join(f'{SL.curve(th[SL.C_CUR], x)*100:+.2f}'
                                                         for x in (38e3, 45e3, 50e3)) + f'   H1 per visit {pv}')
        print(lines[-1], flush=True)
lines.append('\n== adding one new target group to A (model + onset rows + cols): H1 change vs A')
T = SL.T_of(FO.NP, MODELS['+ onset rows + cols'])
tgt = lambda v: re.sub(r'o\d{3}e\d{5}$', '', v)                           # noqa: E731
base = SL.chiG(G1, n1, T @ SL.fitG(g(A)[0], T, np.zeros(FO.NP))[0])
groups = {}
for v in B:
    if new(v):
        groups.setdefault(tgt(v), []).append(v)
res = []
for k, vs in groups.items():
    th = T @ SL.fitG(g(A + vs)[0], T, np.zeros(FO.NP))[0]
    res.append((SL.chiG(G1, n1, th)/base - 1, k, len(vs), sum(data[v][1] for v in vs), max(ng[v] for v in vs)))
for d, k, nv, nn, mg in sorted(res):
    lines.append(f'{k:30s} visits {nv:3d} n {nn:7d} groups {mg:3d}  H1 {d*100:+6.2f} %')
    print(lines[-1], flush=True)
(FL.Path('runs/prism_multi/diff')/f'archive_splits_{LF/1e3:.0f}.txt').write_text('\n'.join(lines) + '\n')
